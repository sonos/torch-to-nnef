"""Measure export time, peak memory and artifact size on fixed models.

Usage:
    python scripts/bench_export.py [--models cnn,transformer] [--repeat 3]
        [--output bench.json] [--compare baseline.json]

Each model is built from a fixed seed with random weights, so nothing is
downloaded and two runs export the same graphs. Every measurement runs in a
fresh Python process: peak RSS only grows within a process, so one model's
peak would hide the next one's.

For each model the export runs twice, with and without the output check
(`check_io`), so the cost of verification shows on its own. Reported:

- ``export_s``: median wall time of the export call;
- ``export_rss_mb``: how much the export raised the process's peak RSS
  above what the built model already held, the largest over the repeats;
- ``artifact_mb``: size of the published archive.

It measures the checkout it lives in. Numbers depend on the machine:
compare runs from one machine only. On the small models, peak RSS moves by
about 10 MB between identical runs: read a change below that as noise. With
``--compare`` the table shows each metric as a ratio to a previous run's
JSON, ``x1.00`` meaning unchanged.
"""

import argparse
import json
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Measure the checkout this script lives in, not whichever torch_to_nnef
# happens to be installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODELS = ("cnn", "transformer", "quantized_mlp", "large_linear")


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # bytes on macOS, kibibytes on Linux
    return peak / (1 << 20) if sys.platform == "darwin" else peak / 1024


def _build(name):
    # pylint: disable=import-outside-toplevel
    import torch
    from torch import nn

    torch.manual_seed(0)
    if name == "cnn":
        layers = []
        channels = 3
        for width in (32, 64, 64, 128, 128, 256):
            layers += [
                nn.Conv2d(channels, width, 3, padding=1),
                nn.BatchNorm2d(width),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            channels = width
        return nn.Sequential(*layers), torch.randn(1, 3, 128, 128)
    if name == "transformer":
        layer = nn.TransformerEncoderLayer(256, 4, 1024, batch_first=True)
        return nn.TransformerEncoder(layer, 4), torch.randn(1, 64, 256)
    if name == "quantized_mlp":
        from torch_to_nnef.tensor.quant import (
            fp_to_tract_q4_0_with_min_max_calibration,
        )

        model = nn.Sequential(*(nn.Linear(1024, 1024) for _ in range(4)))
        for linear in model:
            linear.weight = nn.Parameter(
                fp_to_tract_q4_0_with_min_max_calibration(linear.weight.data),
                requires_grad=False,
            )
        return model, torch.randn(1, 1024)
    if name == "large_linear":
        # 64 MiB of fp32: an export that copies its weights shows here.
        return nn.Linear(4096, 4096), torch.randn(1, 4096)
    raise ValueError(f"unknown model {name!r}: choose from {MODELS}")


def measure_once(name: str, check_io: bool) -> dict:
    """Export one model in this process and return its measurements."""
    # pylint: disable-next=import-outside-toplevel
    from torch_to_nnef import TractNNEF, export_model_to_nnef

    model, inputs = _build(name)
    model = model.eval()
    target = TractNNEF.latest()
    target.check_io = check_io
    before = _peak_rss_mb()
    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        path = export_model_to_nnef(
            model, (inputs,), Path(tmp) / f"{name}.nnef.tgz", target
        )
        elapsed = time.perf_counter() - start
        size = path.stat().st_size
    return {
        "export_s": elapsed,
        "export_rss_mb": max(_peak_rss_mb() - before, 0.0),
        "artifact_mb": size / (1 << 20),
    }


def _run_child(name: str, check_io: bool) -> dict:
    result = subprocess.run(
        [
            sys.executable,
            __file__,
            "--single",
            name,
            "--check-io" if check_io else "--no-check-io",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{name} (check_io={check_io}) failed:\n{result.stderr[-3000:]}"
        )
    return json.loads(result.stdout.strip().splitlines()[-1])


def _environment() -> dict:
    # pylint: disable=import-outside-toplevel
    import torch

    import torch_to_nnef
    from torch_to_nnef import TractNNEF

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "torch_to_nnef": torch_to_nnef.__version__,
        "commit": commit,
        "torch": torch.__version__,
        "tract": str(TractNNEF.latest().version),
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}",
    }


def run(models, repeat: int) -> dict:
    results = []
    for name in models:
        for check_io in (False, True):
            runs = [_run_child(name, check_io) for _ in range(repeat)]
            results.append(
                {
                    "model": name,
                    "check_io": check_io,
                    "export_s": statistics.median(r["export_s"] for r in runs),
                    "export_s_runs": [r["export_s"] for r in runs],
                    "export_rss_mb": max(r["export_rss_mb"] for r in runs),
                    "artifact_mb": runs[0]["artifact_mb"],
                }
            )
    return {"environment": _environment(), "repeat": repeat, "results": results}


def _row(result, baseline=None) -> str:
    label = f"{result['model']:<14} {'check' if result['check_io'] else '-':<6}"
    cells = []
    for key, unit in (
        ("export_s", "s"),
        ("export_rss_mb", "MB"),
        ("artifact_mb", "MB"),
    ):
        value = result[key]
        cell = f"{value:8.2f} {unit:<2}"
        if baseline is not None and baseline.get(key):
            cell += f" x{value / baseline[key]:4.2f}"
        cells.append(cell)
    return label + "  ".join(cells)


def _print_table(report, compare=None):
    previous = {}
    if compare is not None:
        for result in compare["results"]:
            previous[(result["model"], result["check_io"])] = result
    print(
        f"{'model':<14} {'check':<6}{'export':>11}  {'export RSS':>11}  "
        f"{'artifact':>11}"
    )
    for result in report["results"]:
        baseline = previous.get((result["model"], result["check_io"]))
        print(_row(result, baseline))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", maxsplit=1)[0]
    )
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--single", help=argparse.SUPPRESS)
    parser.add_argument(
        "--check-io",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)
    if args.single:
        print(json.dumps(measure_once(args.single, args.check_io)))
        return
    models = [m for m in args.models.split(",") if m]
    for name in models:
        if name not in MODELS:
            parser.error(f"unknown model {name!r}: choose from {MODELS}")
    report = run(models, args.repeat)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    compare = json.loads(args.compare.read_text()) if args.compare else None
    _print_table(report, compare)


if __name__ == "__main__":
    main()
