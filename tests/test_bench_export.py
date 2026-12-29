"""The export benchmark script keeps running."""

import importlib.util
import json
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bench_export.py"


def _load():
    spec = importlib.util.spec_from_file_location("bench_export", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_benchmark_model_builds():
    bench = _load()
    for name in bench.MODELS:
        model, inputs = bench._build(name)
        model.eval()(inputs)


def test_benchmark_reports_and_compares(tmp_path, capsys):
    bench = _load()
    output = tmp_path / "bench.json"
    bench.main(
        ["--models", "large_linear", "--repeat", "1", "--output", str(output)]
    )
    report = json.loads(output.read_text())
    assert {r["check_io"] for r in report["results"]} == {False, True}
    for result in report["results"]:
        assert result["export_s"] > 0
        assert result["artifact_mb"] > 60
    assert report["environment"]["torch_to_nnef"]
    bench.main(
        ["--models", "large_linear", "--repeat", "1", "--compare", str(output)]
    )
    assert " x" in capsys.readouterr().out
