"""The export benchmark keeps running and flags what it should."""

import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "bench_export.py"


def _load():
    spec = importlib.util.spec_from_file_location("bench_export", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _result(side, check_io=False, **metrics):
    values = {
        "export_s": [1.0] * 4,
        "export_rss_mb": [100.0] * 4,
        "artifact_mb": [10.0] * 4,
        "check_rss_mb": [0.0] * 4,
    }
    values.update(metrics)
    return {"side": side, "model": "m", "check_io": check_io, **values}


def _report(*results, failed=()):
    return {
        "environment": {"torch": "2.x", "machine": "Linux x86_64"},
        "commits": {"main": "aaaaaaa", "pr": "bbbbbbb"},
        "repeat": 4,
        "results": list(results),
        "failed": list(failed),
    }


def _status(rows, metric, check_io=False):
    (row,) = [
        r for r in rows if r["metric"] == metric and r["check_io"] is check_io
    ]
    return row["status"]


def _models():
    spec = importlib.util.spec_from_file_location(
        "bench_models", _ROOT / "scripts" / "bench_models.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_model_list_needs_no_torch_and_matches_the_builders():
    assert set(_load().MODELS) == set(_models().BUILDERS)


def test_the_groups_split_every_model_once():
    bench = _load()
    grouped = [name for models in bench.GROUPS.values() for name in models]
    assert sorted(grouped) == sorted(bench.MODELS)


def test_group_reports_render_as_one(tmp_path):
    bench = _load()
    paths = []
    for index, model in enumerate(("cnn", "yolov8n")):
        results = [{**_result(side), "model": model} for side in ("main", "pr")]
        path = tmp_path / f"report-{index}.json"
        path.write_text(json.dumps(_report(*results)))
        paths.append(str(path))
    merged, comment = tmp_path / "merged.json", tmp_path / "comment.md"
    bench.main(
        ["--render", *paths, "--output", str(merged), "--comment", str(comment)]
    )
    report = json.loads(merged.read_text())
    assert {r["model"] for r in report["results"]} == {"cnn", "yolov8n"}
    assert comment.read_text().startswith(bench.MARKER)


@pytest.mark.parametrize("name", _load().MODELS)
def test_every_benchmark_model_builds(name):
    models = _models()
    if name in models.NEEDS_LLM:
        pytest.importorskip("transformers")
        pytest.importorskip("torch_to_nnef_llm")
    case = models.build(name)
    import torch  # noqa: PLC0415

    with torch.no_grad():
        case.model.eval()(*case.args)
    if name == "gemma3_270m_q40":
        from torch_to_nnef.tensor.quant import QTensor  # noqa: PLC0415

        # Every matrix quantized, the tied embedding and lm_head included.
        assert not [
            p
            for p in case.model.parameters()
            if p.dim() >= 2 and not isinstance(p, QTensor)
        ]


@pytest.mark.parametrize(
    "after, status",
    [
        ([1.5] * 4, "regression"),
        ([0.5] * 4, "improvement"),
        ([1.05] * 4, "same"),
    ],
)
def test_changes_beyond_the_floor_are_flagged(after, status):
    bench = _load()
    rows = bench.compare(
        _report(_result("main"), _result("pr", export_s=after))
    )
    assert _status(rows, "export_s") == status
    assert _status(rows, "export_rss_mb") == "same"


def test_a_noisy_metric_widens_its_own_threshold():
    bench = _load()
    noisy = [1.0, 1.4, 0.7, 1.0, 1.3]
    rows = bench.compare(
        _report(
            _result("main", export_s=noisy),
            _result("pr", export_s=[x * 1.3 for x in noisy]),
        )
    )
    assert _status(rows, "export_s") == "same"


def test_small_absolute_changes_are_noise():
    # Peak RSS moves by a few MB between identical runs.
    bench = _load()
    rows = bench.compare(
        _report(
            _result("main", export_rss_mb=[2.0] * 4),
            _result("pr", export_rss_mb=[6.0] * 4),
        )
    )
    assert _status(rows, "export_rss_mb") == "same"


def test_a_change_from_zero_is_flagged():
    bench = _load()
    rows = bench.compare(
        _report(
            _result("main", export_rss_mb=[0.0] * 4),
            _result("pr", export_rss_mb=[150.0] * 4),
        )
    )
    assert _status(rows, "export_rss_mb") == "regression"


def test_comment_puts_primary_regressions_first():
    bench = _load()
    report = _report(
        _result("main"),
        _result("pr", export_rss_mb=[300.0] * 4),
        _result("main", check_io=True, check_rss_mb=[100.0] * 4),
        _result("pr", check_io=True, check_rss_mb=[200.0] * 4),
        failed=[
            {"side": "main", "model": "x", "check_io": True, "reason": "boom"}
        ],
    )
    rows = bench.compare(report)
    assert _status(rows, "check_rss_mb", check_io=True) == "regression"
    comment = bench.render_comment(report, rows, "https://ci/run")
    lines = comment.splitlines()
    assert lines[0] == bench.MARKER
    assert lines[1].startswith("🔴 **Bench vs main: 1 regression(s)**")
    assert "⚠️ 1 secondary" in lines[1]
    assert "| 🔴 **+200.0%** | export peak RSS" in comment
    assert "tract check peak RSS" in comment
    assert "**Failed to run**" in comment
    assert "[run](https://ci/run)" in comment


def test_clean_comparison_says_so():
    bench = _load()
    report = _report(_result("main"), _result("pr"))
    comment = bench.render_comment(report, bench.compare(report))
    assert comment.splitlines()[1] == (
        "✅ **Bench vs main: no change beyond noise**"
    )


def test_benchmark_compares_two_checkouts(tmp_path):
    bench = _load()
    output, comment = tmp_path / "report.json", tmp_path / "comment.md"
    bench.main(
        [
            "--models",
            "cnn",
            "--repeat",
            "2",
            "--against",
            str(_ROOT),
            "--output",
            str(output),
            "--comment",
            str(comment),
        ]
    )
    report = json.loads(output.read_text())
    assert not report["failed"]
    assert {(r["side"], r["check_io"]) for r in report["results"]} == {
        ("main", False),
        ("main", True),
        ("pr", False),
        ("pr", True),
    }
    for result in report["results"]:
        assert len(result["export_s"]) == 2
        assert min(result["artifact_mb"]) > 2
        assert (min(result["check_rss_mb"]) > 0) is result["check_io"]
    assert comment.read_text().startswith(bench.MARKER)


def _fake_child(bench, monkeypatch, fails=()):
    calls = []

    def child(source, model, check_io):
        side = "main" if source == Path("/main") else "pr"
        calls.append(side)
        if (side, model, check_io) in fails:
            raise RuntimeError("export raised")
        return {
            "export_s": 1.0,
            "export_rss_mb": 100.0,
            "artifact_mb": 10.0,
            "check_rss_mb": 50.0 if check_io else 0.0,
        }

    monkeypatch.setattr(bench, "_run_child", child)
    monkeypatch.setattr(bench, "_environment", lambda: {"torch": "2.x"})
    monkeypatch.setattr(bench, "_commit", lambda source: "abc1234")
    return calls


@pytest.mark.parametrize("repeat", [1, 2, 3, 5, 6])
@pytest.mark.parametrize("against", [False, True])
def test_each_side_runs_as_often_as_asked(monkeypatch, repeat, against):
    bench = _load()
    _fake_child(bench, monkeypatch)
    sides = (
        {"main": Path("/main"), "pr": Path("/pr")}
        if against
        else {"pr": Path("/pr")}
    )
    report = bench.run(sides, ["cnn"], repeat)
    assert report["repeat"] == repeat
    for result in report["results"]:
        assert len(result["export_s"]) == repeat


def test_an_export_the_pr_breaks_is_a_regression(monkeypatch):
    bench = _load()
    _fake_child(bench, monkeypatch, fails={("pr", "transformer", False)})
    report = bench.run(
        {"main": Path("/main"), "pr": Path("/pr")}, ["cnn", "transformer"], 2
    )
    report = bench.trusted(report)
    comment = bench.render_comment(report, bench.compare(report))
    head = comment.splitlines()[1]
    assert head.startswith("🔴 **Bench vs main: 1 regression(s)**")
    assert "| 🔴 **fails** | export | `transformer` |" in comment


def test_a_run_failing_on_both_sides_is_not_the_prs_doing(monkeypatch):
    bench = _load()
    _fake_child(
        bench,
        monkeypatch,
        fails={("pr", "cnn", True), ("main", "cnn", True)},
    )
    report = bench.run({"main": Path("/main"), "pr": Path("/pr")}, ["cnn"], 2)
    comment = bench.render_comment(report, bench.compare(report))
    assert "🔴" not in comment.splitlines()[1]
    assert "**Failed to run**" in comment


def test_rendered_comment_keeps_only_numbers_and_known_names(tmp_path):
    # The report comes from the PR's code: its text must not reach the
    # comment as markdown, HTML or mentions.
    bench = _load()
    report = _report(
        _result("main"),
        _result("pr"),
        failed=[
            {
                "side": "pr",
                "model": "cnn",
                "check_io": False,
                "reason": "@sonos/everyone <img src=x> [click](https://x)",
            },
            {
                "side": "pr",
                "model": "transformer",
                "check_io": False,
                "reason": "https://phish.example/login www.phish.example",
            },
            {"side": "pr", "model": "@evil", "check_io": False, "reason": "x"},
        ],
    )
    report["results"].append(_result("pr", model="@evil"))
    report["results"][-1]["model"] = "[evil](https://x)"
    report["commits"]["pr"] = "`@sonos/everyone`"
    report["environment"]["torch"] = "<script>"
    report["environment"]["machine"] = "www.phish.example"
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    comment = tmp_path / "comment.md"
    bench.main(["--render", str(path), "--comment", str(comment)])
    text = comment.read_text()
    assert text.startswith(bench.MARKER)
    for unsafe in ("@", "<img", "<script", "](", "evil"):
        assert unsafe not in text
    # GitHub links URLs in plain text, never inside code spans.
    outside_code = re.sub(r"`[^`]*`", "", text)
    assert "phish" in text
    assert "phish" not in outside_code


@pytest.mark.skipif(
    not Path("/proc/self/clear_refs").exists(),
    reason="the peak RSS can only be reset on Linux",
)
def test_export_memory_counts_from_current_rss():
    # Memory used and freed before the export must not hide what the
    # export itself allocates.
    import torch  # pylint: disable=import-outside-toplevel

    bench = _load()
    freed = torch.ones(50_000_000)  # 200 MB
    del freed
    read = bench._rss_probe()
    kept = torch.ones(25_000_000)  # 100 MB
    assert read() > 80
    del kept


def test_group_reports_render_missing_groups_as_failed(tmp_path):
    bench = _load()
    results = [{**_result(side), "model": "cnn"} for side in ("main", "pr")]
    path = tmp_path / "report-small.json"
    path.write_text(json.dumps(_report(*results)))
    merged = tmp_path / "merged.json"
    bench.main(["--render", str(path), "--complete", "--output", str(merged)])
    report = json.loads(merged.read_text())
    missing = {(f["side"], f["model"]) for f in report["failed"]}
    assert missing == {
        (side, model)
        for model in bench.MODELS
        if model != "cnn"
        for side in ("main", "pr")
    }
    # No group reported at all: every model shows as failed, nothing crashes.
    bench.main(["--render", "--complete", "--output", str(merged)])
    assert len(json.loads(merged.read_text())["failed"]) == 2 * len(
        bench.MODELS
    )


@pytest.mark.parametrize(
    "outcome, reason",
    [("hang", "no result after"), ("silent", "without a measurement")],
)
def test_a_hung_or_silent_export_is_recorded_as_failed(
    monkeypatch, outcome, reason
):
    bench = _load()

    def fake_run(command, env):
        if outcome == "hang":
            raise subprocess.TimeoutExpired(command, bench.EXPORT_TIMEOUT_S)
        return 0, "", ""

    monkeypatch.setattr(bench, "_run_bounded", fake_run)
    report = bench.run({"pr": _ROOT}, ["cnn"], 1)
    assert not report["results"]
    assert [f["model"] for f in report["failed"]] == ["cnn", "cnn"]
    assert all(reason in f["reason"] for f in report["failed"])


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_a_timeout_also_kills_what_the_export_started(tmp_path):
    bench = _load()
    pid_file = tmp_path / "grandchild.pid"
    # The child starts a long process, as the output check starts tract.
    script = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(60)\n"
    )
    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        bench._run_bounded([sys.executable, "-c", script], None, timeout=3)
    # Left alive, it would also hold the output pipes, so the call waits.
    assert time.monotonic() - start < 30
    grandchild = int(pid_file.read_text())
    for _ in range(50):
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.kill(grandchild, signal.SIGKILL)
    pytest.fail("the process the export started outlived the timeout")
