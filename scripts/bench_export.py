"""Compare export time, peak memory and archive size against main.

Usage:
    python scripts/bench_export.py --against ../main-checkout
        [--models cnn,yolov8n | --group small] [--repeat 5]
        [--output report.json] [--comment comment.md]
    python scripts/bench_export.py [--models ...] [--repeat 3]
    python scripts/bench_export.py --render report.json... --comment c.md

With ``--against``, the checkout this script lives in (the PR) and the
checkout given (the reference, usually main) run on the same machine, in
alternating order (main, PR, PR, main, then the reverse), so a machine that
slows down during the run weighs on both sides alike. Without it, only this
checkout is measured.

Each model, in scripts/bench_models.py, is built from a fixed seed with
random weights, so nothing is downloaded and both sides export the same
graphs. Besides small synthetic graphs, they include MobileNetV3-Large,
YOLOv8n and Gemma 3 270M at full size, the last two in fp32 and with Q4_0
weights, and scaled-down Qwen3-MoE and Nemotron-H layouts, for the MoE and
Mamba-2 extractors. Every measurement runs in
a fresh Python process: peak RSS only grows within a process, so one
model's peak would hide the next one's.

Each model is exported without the output check (``check_io``), and the
models in ``CHECKED`` once more with it, so the cost of verification shows
on its own. Measured:

- ``export_s``: wall time of the export call;
- ``export_rss_mb``: how much the export raised the process's peak RSS
  above its RSS once the model is built. On Linux the peak is reset
  before the export; elsewhere it is measured from the peak of the build,
  which can hide memory the build used and freed;
- ``artifact_mb``: size of the published archive;
- ``check_rss_mb``: peak RSS of tract's own process during the output
  check, which runs apart from the export's.

A change is flagged only when it beats both a floor and ``K`` times the
metric's own noise, the median absolute deviation of its repeats on either
side: a noisy metric widens its own threshold. The primary metrics are the
export's time and memory, and the archive size. The rows with the output
check are secondary, since tract's own run dominates them.
"""

import argparse
import gc
import json
import math
import os
import platform
import re
import resource
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Kept in step with bench_models.BUILDERS, which needs torch: this list
# does not, so bench-comment.yml can check a report without installing it.
MODELS = (
    "cnn",
    "transformer",
    "deep_transformer",
    "dynamic_transformer",
    "lstm",
    "streaming_lstm",
    "quantized_mlp",
    "large_linear",
    "mobilenet_v3",
    "yolov8n",
    "yolov8n_q40",
    "gemma3_270m",
    "gemma3_270m_q40",
    "qwen3_moe_q40",
    "nemotron_h",
)
# The output check runs tract, whose own time and memory dominate the row:
# a few models are enough to follow its cost.
CHECKED = frozenset({"cnn", "transformer", "quantized_mlp", "yolov8n"})
# The Bench workflow runs each group on its own runner, both sides of it on
# the same one, and merges the reports: one runner would take too long.
GROUPS = {
    "small": (
        "cnn",
        "transformer",
        "deep_transformer",
        "dynamic_transformer",
        "lstm",
        "streaming_lstm",
        "quantized_mlp",
        "large_linear",
        "mobilenet_v3",
    ),
    "yolo": ("yolov8n", "yolov8n_q40"),
    "gemma": ("gemma3_270m", "gemma3_270m_q40"),
    "moe": ("qwen3_moe_q40", "nemotron_h"),
}
METRICS = ("export_s", "export_rss_mb", "artifact_mb", "check_rss_mb")
MARKER = "<!-- t2n-bench-vs-main -->"
# A hung export is recorded as failed rather than stalling its whole group.
EXPORT_TIMEOUT_S = 600

# A change flags when |delta| >= max(floor, K * noise) and it is larger
# than MIN_ABS, noise being the relative median absolute deviation of the
# metric's repeats.
K = 3.0
FLOORS = {
    "export_s": 0.10,
    "export_rss_mb": 0.10,
    "artifact_mb": 0.01,
    "check_rss_mb": 0.10,
}
# Peak RSS moves by a few MB between identical runs of the small models.
# A delta from a zero baseline is taken relative to this much.
MIN_ABS = {
    "export_s": 0.05,
    "export_rss_mb": 8.0,
    "artifact_mb": 0.01,
    "check_rss_mb": 8.0,
}
LABELS = {
    "export_s": "export time",
    "export_rss_mb": "export peak RSS",
    "artifact_mb": "archive size",
    "check_rss_mb": "tract check peak RSS",
}


def _peak_rss_mb(who=resource.RUSAGE_SELF) -> float:
    peak = resource.getrusage(who).ru_maxrss
    # bytes on macOS, kibibytes on Linux
    return peak / (1 << 20) if sys.platform == "darwin" else peak / 1024


def _status_mb(key: str) -> float:
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith(f"{key}:"):
                return int(line.split()[1]) / 1024  # kB
    raise OSError(f"no {key} in /proc/self/status")


def _rss_probe():
    """Start measuring how much RSS grows; return the reading function."""
    gc.collect()
    try:
        # Linux: writing 5 resets the peak RSS (VmHWM) to the current RSS,
        # so memory that building the model used and freed hides nothing.
        with open("/proc/self/clear_refs", "w", encoding="ascii") as refs:
            refs.write("5")
        start = _status_mb("VmRSS")
        return lambda: max(_status_mb("VmHWM") - start, 0.0)
    except OSError:
        before = _peak_rss_mb()
        return lambda: max(_peak_rss_mb() - before, 0.0)


def _modes(model: str) -> tuple:
    return (False, True) if model in CHECKED else (False,)


def measure_once(name: str, check_io: bool) -> dict:
    """Export one model in this process and return its measurements."""
    # pylint: disable=import-outside-toplevel
    import torch

    from torch_to_nnef import TractNNEF, export_model_to_nnef
    from torch_to_nnef.inference_target.tract import TractCheckTolerance

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bench_models import build

    case = build(name)
    model = case.model.eval()
    target = TractNNEF.latest()
    if case.dynamic_axes:
        target = target.with_dynamic_axes(case.dynamic_axes)
    if case.tolerance:
        target = target.with_check_io_tolerance(
            TractCheckTolerance(case.tolerance)
        )
    target.check_io = check_io
    export_rss = _rss_probe()
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        start = time.perf_counter()
        path = export_model_to_nnef(
            model,
            case.args,
            Path(tmp) / f"{name}.nnef.tgz",
            target,
            **case.options,
        )
        elapsed = time.perf_counter() - start
        size = path.stat().st_size
    return {
        "export_s": elapsed,
        "export_rss_mb": export_rss(),
        "artifact_mb": size / (1 << 20),
        # tract runs the output check as a child process of this one.
        "check_rss_mb": _peak_rss_mb(resource.RUSAGE_CHILDREN)
        if check_io
        else 0.0,
    }


def _run_bounded(command, env, timeout=EXPORT_TIMEOUT_S):
    """Run ``command``; past ``timeout``, kill it with what it started.

    The child runs in a session of its own, so the tract process the
    output check starts is killed with it, rather than left running and
    slowing every later measurement.
    """
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
    return process.returncode, stdout, stderr


def _run_child(source: Path, name: str, check_io: bool) -> dict:
    """Measure one export of ``source``'s torch_to_nnef in a new process."""
    env = dict(os.environ)
    # Each side's own torch_to_nnef_llm too, which the LLM models use.
    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            [
                str(source),
                str(source / "packages" / "llm"),
                env.get("PYTHONPATH"),
            ],
        )
    )
    env["HF_HUB_OFFLINE"] = "1"
    command = [
        sys.executable,
        __file__,
        "--single",
        name,
        "--source",
        str(source),
        "--check-io" if check_io else "--no-check-io",
    ]
    try:
        returncode, stdout, stderr = _run_bounded(command, env)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"no result after {EXPORT_TIMEOUT_S} s, stopped"
        ) from error
    if returncode != 0:
        lines = stderr.strip().splitlines() or ["no output"]
        raise RuntimeError(lines[-1][:300])
    try:
        return json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, ValueError) as error:
        raise RuntimeError("exited without a measurement") from error


def _commit(source: Path):
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=source,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _environment() -> dict:
    # pylint: disable-next=import-outside-toplevel
    import torch

    return {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}",
    }


def run(sides: dict, models, repeat: int) -> dict:
    """Measure every model ``repeat`` times on every side.

    ``sides`` maps a side name to the checkout it measures. The order of
    sides alternates: A B B A, then B A A B, so drift over the run weighs
    on both sides alike.
    """
    names = list(sides)
    runs = {
        (side, model, check_io): []
        for side in names
        for model in models
        for check_io in _modes(model)
    }
    failed = {}
    for index in range(math.ceil(repeat / 2)):
        order = names if index % 2 == 0 else names[::-1]
        # Each round runs every side twice, the last one once if odd.
        sequence = (*order, *order[::-1]) if 2 * index + 2 <= repeat else order
        for model in models:
            for check_io in _modes(model):
                for side in sequence:
                    key = (side, model, check_io)
                    if key in failed:
                        continue
                    try:
                        runs[key].append(
                            _run_child(sides[side], model, check_io)
                        )
                    except RuntimeError as error:
                        failed[key] = str(error)
    results = []
    for (side, model, check_io), samples in runs.items():
        if (side, model, check_io) in failed or not samples:
            continue
        results.append(
            {
                "side": side,
                "model": model,
                "check_io": check_io,
                **{
                    metric: [sample[metric] for sample in samples]
                    for metric in METRICS
                },
            }
        )
    return {
        "environment": _environment(),
        "commits": {side: _commit(path) for side, path in sides.items()},
        "repeat": repeat,
        "results": results,
        "failed": [
            {"side": side, "model": model, "check_io": check_io, "reason": why}
            for (side, model, check_io), why in failed.items()
        ],
    }


def _noise(samples) -> float:
    """Relative median absolute deviation of repeated measurements."""
    center = statistics.median(samples)
    if center == 0:
        return 0.0
    deviation = statistics.median(abs(value - center) for value in samples)
    return deviation / center


def compare(report: dict, reference: str = "main", candidate: str = "pr"):
    """Classify each metric of ``candidate`` against ``reference``."""
    by_key = {
        (r["side"], r["model"], r["check_io"]): r for r in report["results"]
    }
    rows = []
    for (side, model, check_io), ref in by_key.items():
        new = by_key.get((candidate, model, check_io))
        if side != reference or new is None:
            continue
        for metric in METRICS:
            # The archive is the same with or without the check.
            if metric == ("artifact_mb" if check_io else "check_rss_mb"):
                continue
            before = statistics.median(ref[metric])
            after = statistics.median(new[metric])
            delta = (after - before) / (before or MIN_ABS[metric])
            threshold = max(
                FLOORS[metric],
                K * max(_noise(ref[metric]), _noise(new[metric])),
            )
            status = "same"
            if (
                abs(delta) >= threshold
                and abs(after - before) >= MIN_ABS[metric]
            ):
                status = "regression" if delta > 0 else "improvement"
            rows.append(
                {
                    "model": model,
                    "check_io": check_io,
                    "metric": metric,
                    "primary": not check_io,
                    "before": before,
                    "after": after,
                    "delta": delta,
                    "threshold": threshold,
                    "status": status,
                }
            )
    rows.sort(key=lambda r: -abs(r["delta"]))
    return rows


def _fmt(metric: str, value: float) -> str:
    if metric == "export_s":
        return f"{value * 1000:.0f} ms" if value < 1 else f"{value:.2f} s"
    return f"{value:.1f} MB"


def _mode(row) -> str:
    return "with output check" if row["check_io"] else "export only"


def _table(rows, icon) -> list:
    lines = ["| Δ | metric | model | main → PR |", "|---|---|---|---|"]
    for row in rows:
        lines.append(
            f"| {icon} **{row['delta']:+.1%}** "
            f"| {LABELS[row['metric']]} "
            f"| `{row['model']}` "
            f"| {_fmt(row['metric'], row['before'])} → "
            f"{_fmt(row['metric'], row['after'])} |"
        )
    return lines


def broken(report: dict) -> list:
    """Runs that fail on the PR side only: the PR broke them."""
    reference_failed = {
        (f["model"], f["check_io"])
        for f in report["failed"]
        if f["side"] != "pr"
    }
    return [
        f
        for f in report["failed"]
        if f["side"] == "pr"
        and (f["model"], f["check_io"]) not in reference_failed
    ]


def _broken_table(failures) -> list:
    lines = ["| Δ | run | model | main → PR |", "|---|---|---|---|"]
    for fail in failures:
        run_name = "export with output check" if fail["check_io"] else "export"
        lines.append(
            f"| 🔴 **fails** | {run_name} | `{fail['model']}` "
            f"| runs → fails: {_code(fail['reason'])} |"
        )
    return lines


def _head(regressions, improvements, secondary) -> str:
    if regressions:
        head = f"🔴 **Bench vs main: {len(regressions)} regression(s)**"
    elif improvements:
        head = (
            "🟢 **Bench vs main: no regression, "
            f"{len(improvements)} improvement(s)**"
        )
    else:
        head = "✅ **Bench vs main: no change beyond noise**"
    if secondary:
        head += f" · ⚠️ {len(secondary)} secondary"
    return head


def _failed_table(failed) -> list:
    lines = [
        "**Failed to run**: no numbers for these, they are left out of the "
        "comparison",
        "",
        "| side | model | output check | reason |",
        "|---|---|---|---|",
    ]
    for fail in failed:
        lines.append(
            f"| {fail['side']} | `{fail['model']}` "
            f"| {'yes' if fail['check_io'] else 'no'} "
            f"| {_code(fail['reason'])} |"
        )
    return [*lines, ""]


def _all_rows(rows) -> list:
    lines = [
        "<details><summary>All measurements</summary>",
        "",
        "| model | mode | metric | main | PR | Δ | flags beyond |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in sorted(
        rows, key=lambda r: (r["model"], r["check_io"], r["metric"])
    ):
        lines.append(
            f"| `{row['model']}` | {_mode(row)} | {LABELS[row['metric']]} "
            f"| {_fmt(row['metric'], row['before'])} "
            f"| {_fmt(row['metric'], row['after'])} "
            f"| {row['delta']:+.1%} | ±{row['threshold']:.0%} |"
        )
    return [*lines, "", "</details>", ""]


def render_comment(report: dict, rows, run_url=None) -> str:
    """Render the comparison as a PR comment, regressions first."""

    def pick(primary, status):
        return [
            r for r in rows if r["primary"] is primary and r["status"] == status
        ]

    regressions = pick(True, "regression")
    improvements = pick(True, "improvement")
    secondary = pick(False, "regression")
    failures = broken(report)
    commits = report["commits"]
    environment = report["environment"]
    reference = (
        f"_Reference: main at `{commits.get('main')}`, PR at "
        f"`{commits.get('pr')}`, both run alternately on each runner, "
        f"{report['repeat']} runs each · torch "
        f"{_code(environment.get('torch', ''))}, "
        f"{_code(environment.get('machine', ''))}"
    )
    if run_url:
        reference += f" · full report → [run]({run_url})"
    lines = [
        MARKER,
        _head([*failures, *regressions], improvements, secondary),
        "",
        reference + "_",
        "",
        "**Export**: time, peak RSS and archive size",
        "",
    ]
    if failures:
        lines += [*_broken_table(failures), ""]
    if regressions:
        lines += [*_table(regressions, "🔴"), ""]
    elif not failures:
        lines += ["_no regression_", ""]
    if improvements:
        lines += ["**Improvements**", "", *_table(improvements, "🟢"), ""]
    if secondary:
        lines += [
            f"<details><summary>⚠️ {len(secondary)} secondary "
            "regression(s), with the output check</summary>",
            "",
            *_table(secondary, "⚠️"),
            "",
            "</details>",
            "",
        ]
    if report["failed"]:
        lines += _failed_table(report["failed"])
    lines += _all_rows(rows)
    lines += [
        "---",
        "",
        "_Bench numbers come from shared CI runners and do produce false "
        "positives: a flagged row is not on its own evidence of a real "
        "regression, and a clean report is not proof there is none._",
        "",
    ]
    return "\n".join(lines)


def _code(text) -> str:
    """Show text as a code span, where GitHub links no URL."""
    # `_plain` leaves no backtick that could end the span early.
    return f"`{str(text).replace('`', ' ').strip() or '?'}`"


def _plain(text, limit: int) -> str:
    """Keep only characters that cannot form markdown, HTML or mentions."""
    return re.sub(r"[^A-Za-z0-9 .,:;=+()/_'-]", " ", str(text))[:limit]


def _numbers(values) -> list:
    numbers = [float(value) for value in list(values)[:100]]
    if not numbers or not all(math.isfinite(n) for n in numbers):
        raise ValueError("not a list of finite numbers")
    return numbers


def trusted(report: dict) -> dict:
    """Rebuild a report from its numbers and known names only.

    The report may come from a PR's code, so none of its text reaches the
    comment as is: models and sides must be known names, commits hex, and
    other text is stripped of anything markdown or HTML could use.
    """

    def known(entry):
        return (
            entry.get("side") in ("main", "pr")
            and entry.get("model") in MODELS
            and isinstance(entry.get("check_io"), bool)
        )

    results = []
    for result in report.get("results", []):
        try:
            if known(result):
                results.append(
                    {
                        **{k: result[k] for k in ("side", "model", "check_io")},
                        **{m: _numbers(result[m]) for m in METRICS},
                    }
                )
        except (KeyError, TypeError, ValueError):
            continue
    commits = {
        side: commit
        for side, commit in report.get("commits", {}).items()
        if side in ("main", "pr")
        and isinstance(commit, str)
        and re.fullmatch("[0-9a-f]{4,40}", commit)
    }
    environment = report.get("environment", {})
    return {
        "environment": {
            key: _plain(environment.get(key, "?"), 40)
            for key in ("torch", "python", "machine")
        },
        "commits": commits,
        "repeat": int(report.get("repeat", 0)),
        "results": results,
        "failed": [
            {
                **{k: fail[k] for k in ("side", "model", "check_io")},
                "reason": _plain(fail.get("reason", ""), 200),
            }
            for fail in report.get("failed", [])
            if known(fail)
        ],
    }


def merge(reports, complete: bool = False) -> dict:
    """Join the reports of model groups measured on separate runners.

    With ``complete``, a model no report covers, because its group's runner
    failed or timed out, is listed as failed on both sides rather than
    silently left out.
    """
    merged = {
        "environment": {},
        "commits": {},
        "repeat": 0,
        **(reports[0] if reports else {}),
    }
    merged["results"] = [r for report in reports for r in report["results"]]
    merged["failed"] = [f for report in reports for f in report["failed"]]
    if complete:
        covered = {e["model"] for e in merged["results"] + merged["failed"]}
        merged["failed"] += [
            {
                "side": side,
                "model": model,
                "check_io": False,
                "reason": "no report: the runner of its group failed",
            }
            for model in MODELS
            if model not in covered
            for side in ("main", "pr")
        ]
    return merged


def _print_single(report: dict):
    print(f"{'model':<20} {'check':<6}{'export':>10}  {'peak RSS':>10}")
    for result in report["results"]:
        print(
            f"{result['model']:<20} "
            f"{'yes' if result['check_io'] else 'no':<6}"
            f"{_fmt('export_s', statistics.median(result['export_s'])):>10}"
            f"  {_fmt('export_rss_mb', max(result['export_rss_mb'])):>10}"
            f"  {_fmt('artifact_mb', result['artifact_mb'][0]):>10}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", maxsplit=1)[0]
    )
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument(
        "--group", choices=sorted(GROUPS), help="measure one group of models"
    )
    parser.add_argument(
        "--repeat",
        type=int,
        help="runs per side (default 6 against a checkout, 3 alone)",
    )
    parser.add_argument(
        "--against", type=Path, help="checkout to compare with, usually main"
    )
    parser.add_argument("--output", type=Path, help="write the JSON report")
    parser.add_argument(
        "--comment", type=Path, help="write the comparison as markdown"
    )
    parser.add_argument("--run-url", help="link the comment to a CI run")
    parser.add_argument(
        "--render",
        type=Path,
        nargs="*",
        help="only render --comment from JSON reports, merged, measuring"
        " nothing; --output writes the merged report",
    )
    parser.add_argument(
        "--complete",
        action="store_true",
        help="with --render, list models that no report covers as failed",
    )
    parser.add_argument("--single", help=argparse.SUPPRESS)
    parser.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--check-io",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)
    if args.render is not None:
        report = trusted(
            merge(
                [json.loads(path.read_text()) for path in args.render],
                complete=args.complete,
            )
        )
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        comment = render_comment(report, compare(report), args.run_url)
        if args.comment:
            args.comment.write_text(comment)
        print(comment)
        return
    if args.single:
        # Measure the checkout asked for, not an installed torch_to_nnef.
        sys.path.insert(0, str(args.source or ROOT))
        print(json.dumps(measure_once(args.single, args.check_io)))
        return
    models = [m for m in args.models.split(",") if m]
    if args.group:
        models = list(GROUPS[args.group])
    for name in models:
        if name not in MODELS:
            parser.error(f"unknown model {name!r}: choose from {MODELS}")
    if args.comment and not args.against:
        parser.error("--comment needs --against")
    sides = {"pr": ROOT}
    if args.against:
        sides = {"main": args.against.resolve(), "pr": ROOT}
    repeat = args.repeat or (6 if args.against else 3)
    report = run(sides, models, repeat)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not args.against:
        _print_single(report)
        return
    # The comment shows the same, sanitized report bench-comment.yml posts.
    report = trusted(report)
    rows = compare(report)
    comment = render_comment(report, rows, args.run_url)
    if args.comment:
        args.comment.write_text(comment)
    print(comment)


if __name__ == "__main__":
    main()
