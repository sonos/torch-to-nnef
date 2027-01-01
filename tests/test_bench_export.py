"""The export benchmark keeps running and flags what it should."""

import importlib.util
import json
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


def test_every_benchmark_model_builds():
    bench = _load()
    for name in bench.MODELS:
        model, inputs = bench._build(name)
        model.eval()(inputs)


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
            {"side": "pr", "model": "x", "check_io": True, "reason": "boom"}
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
            "large_linear",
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
        assert min(result["artifact_mb"]) > 60
        assert (min(result["check_rss_mb"]) > 0) is result["check_io"]
    assert comment.read_text().startswith(bench.MARKER)
