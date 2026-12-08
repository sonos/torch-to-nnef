"""Check Silero's explicit-state NNEF model under arbitrary audio chunking."""

import argparse
import hashlib
import importlib.metadata
import importlib.resources
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
FRAME = 512
CONTEXT = 64
ATOL = 1e-5
RTOL = 1e-4
# Float32 kernel differences accumulate in the recurrent cell state.
# Probabilities keep the tighter ATOL; chunking itself must be bit-exact.
STATE_ATOL = 1e-4


class StreamingVAD:
    """Frame mono 16 kHz audio; keep context and recurrent state per stream."""

    def __init__(self, step):
        self.step = step
        self.pending = np.empty(0, dtype=np.float32)
        self.context = np.zeros((1, CONTEXT), dtype=np.float32)
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.closed = False

    def reset(self):
        self.pending = np.empty(0, dtype=np.float32)
        self.context = np.zeros((1, CONTEXT), dtype=np.float32)
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.closed = False

    def _frame(self, frame):
        x = np.concatenate((self.context, frame.reshape(1, FRAME)), axis=1)
        prob, state = self.step(x, self.state)
        self.state = np.asarray(state, dtype=np.float32).copy()
        self.context = frame[-CONTEXT:].reshape(1, CONTEXT).copy()
        return float(np.asarray(prob).item())

    def feed(self, samples):
        if self.closed:
            raise ValueError("stream finished; reset before feeding more audio")
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("expected mono audio as a one-dimensional array")
        audio = np.concatenate((self.pending, samples))
        end = len(audio) - len(audio) % FRAME
        probs = [
            self._frame(audio[i : i + FRAME]) for i in range(0, end, FRAME)
        ]
        self.pending = audio[end:].copy()
        return np.asarray(probs, dtype=np.float32)

    def finish(self):
        """Pad only the final partial frame; exact boundaries add no frame."""
        if self.closed:
            return np.empty(0, dtype=np.float32)
        probs = np.empty(0, dtype=np.float32)
        if self.pending.size:
            frame = np.pad(self.pending, (0, FRAME - self.pending.size))
            probs = np.asarray([self._frame(frame)], dtype=np.float32)
        self.pending = np.empty(0, dtype=np.float32)
        self.closed = True
        return probs


def load_tract(model_path):
    import tract  # pylint: disable=import-outside-toplevel

    model = tract.nnef().load(str(model_path))
    plan = model.into_runnable()
    execution = plan.spawn_state()

    def step(x, state):
        out = execution.run([x, state])
        return out[0].to_numpy().copy(), out[1].to_numpy().copy()

    return step


def fixtures(seconds=3):
    """Synthetic signals test numerical equivalence, not speech accuracy."""
    rng = np.random.default_rng(42)
    t = np.arange(seconds * SAMPLE_RATE + 137) / SAMPLE_RATE
    mixed = 0.15 * np.sin(2 * np.pi * 180 * t) + 0.04 * rng.normal(size=t.size)
    mixed[:FRAME] = 0
    mixed[SAMPLE_RATE : SAMPLE_RATE + 700] = 0
    impulses = np.zeros(3 * FRAME, dtype=np.float32)
    impulses[[0, FRAME - 1, FRAME, 2 * FRAME - 1, 3 * FRAME - 1]] = 0.8
    return {
        "empty": np.empty(0, dtype=np.float32),
        "short_tail": mixed[FRAME : FRAME + 137].astype(np.float32),
        "silence_exact": np.zeros(2 * FRAME, dtype=np.float32),
        "boundary_impulses": impulses,
        "mixed_with_tail": mixed.astype(np.float32),
    }


def run_chunks(stream, audio, pattern):
    output = []
    pos, index = 0, 0
    while pos < len(audio):
        end = min(pos + pattern[index % len(pattern)], len(audio))
        output.extend(stream.feed(audio[pos:end]))
        # No partial frame is emitted before finish, regardless of chunk size.
        assert len(output) == end // FRAME
        assert stream.pending.size == end % FRAME
        pos, index = end, index + 1
    output.extend(stream.finish())
    assert len(output) == (len(audio) + FRAME - 1) // FRAME
    state = stream.state.copy()
    assert stream.finish().size == 0
    np.testing.assert_array_equal(stream.state, state)
    return np.asarray(output, dtype=np.float32)


def reference(model, audio):
    import torch  # pylint: disable=import-outside-toplevel

    if not audio.size:
        return (
            np.empty(0, dtype=np.float32),
            [],
            np.zeros((1, CONTEXT), np.float32),
        )
    # The helper rejects clips shorter than one frame before its own padding.
    padded = np.pad(audio, (0, (-len(audio)) % FRAME))
    with torch.inference_mode():
        whole_input = audio if len(audio) >= FRAME else padded
        whole = model.audio_forward(
            torch.from_numpy(whole_input.copy()), SAMPLE_RATE
        )
        whole = whole.numpy().ravel().copy()
        model.reset_states()
        probs, states = [], []
        for start in range(0, len(padded), FRAME):
            frame = torch.from_numpy(padded[start : start + FRAME].copy())
            probs.append(model(frame, SAMPLE_RATE).item())
            states.append(model._state.numpy().copy())  # pylint: disable=protected-access
        context = model._context.numpy().copy()  # pylint: disable=protected-access
    np.testing.assert_allclose(probs, whole, rtol=0, atol=0)
    return whole, states, context


def validate(model_path):
    import torch  # pylint: disable=import-outside-toplevel
    from silero_vad import load_silero_vad  # pylint: disable=import-outside-toplevel

    torch.set_num_threads(1)
    model = load_silero_vad()
    step = load_tract(model_path)
    patterns = [(FRAME,), (1, 127, 1024, 65, 333), (8192, 17, 511)]
    results, states = [], []

    def record_step(x, state):
        prob, new_state = step(x, state)
        states.append(new_state.copy())
        return prob, new_state

    stream = StreamingVAD(record_step)
    for name, audio in fixtures(seconds=30).items():
        expected, expected_states, expected_context = reference(model, audio)
        baseline_probs, baseline_states = None, None
        for pattern in patterns:
            # Reuse the adapter across unrelated clips to check explicit reset.
            stream.reset()
            states.clear()
            actual = run_chunks(stream, audio, pattern)
            np.testing.assert_allclose(
                actual, expected, rtol=RTOL, atol=ATOL, equal_nan=False
            )
            assert len(states) == len(expected_states)
            state_error = 0.0
            for got, want in zip(states, expected_states, strict=True):
                np.testing.assert_allclose(
                    got, want, rtol=RTOL, atol=STATE_ATOL, equal_nan=False
                )
                state_error = max(
                    state_error, float(np.max(np.abs(got - want)))
                )
            np.testing.assert_array_equal(stream.context, expected_context)
            if baseline_probs is None:
                baseline_probs = actual.copy()
                baseline_states = [state.copy() for state in states]
            else:
                np.testing.assert_array_equal(actual, baseline_probs)
                for got, want in zip(states, baseline_states, strict=True):
                    np.testing.assert_array_equal(got, want)
            results.append(
                {
                    "signal": name,
                    "samples": len(audio),
                    "chunk_pattern": pattern,
                    "frames": len(actual),
                    "max_probability_error": float(
                        np.max(np.abs(actual - expected))
                    )
                    if actual.size
                    else 0.0,
                    "max_state_error": state_error,
                }
            )
    return results


def peak_rss_bytes():
    # macOS reports bytes, Linux reports KiB. This is process high-water RSS.
    if sys.platform == "win32":
        return None
    import resource  # pylint: disable=import-outside-toplevel

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def benchmark_worker(model_path, iterations):
    """Fresh process: excludes PyTorch and exporter memory from the peak."""
    import tract  # pylint: disable=import-outside-toplevel

    baseline = peak_rss_bytes()
    step = load_tract(model_path)
    stream = StreamingVAD(step)
    audio = fixtures()["mixed_with_tail"]
    frames = [
        audio[i : i + FRAME] for i in range(0, len(audio) - FRAME + 1, FRAME)
    ]
    for i in range(16):
        stream.feed(frames[i % len(frames)])
    stream.reset()
    durations = []
    for i in range(iterations):
        begin = time.perf_counter_ns()
        stream.feed(frames[i % len(frames)])
        durations.append((time.perf_counter_ns() - begin) / 1e6)
    return {
        "tract_version": tract.version(),
        "iterations": iterations,
        "frame_samples": FRAME,
        "frame_ms": 1000 * FRAME / SAMPLE_RATE,
        "warm_frame_ms_p50": float(np.percentile(durations, 50)),
        "warm_frame_ms_p95": float(np.percentile(durations, 95)),
        "warm_frame_ms_max": max(durations),
        "real_time_factor": sum(durations)
        / (iterations * 1000 * FRAME / SAMPLE_RATE),
        "baseline_process_peak_rss_bytes": baseline,
        "process_peak_rss_bytes": peak_rss_bytes(),
        "timing_scope": (
            "warm framing + inference + explicit state feedback; "
            "excludes model load/export"
        ),
        "memory_scope": (
            "isolated Tract worker high-water RSS including Python, "
            "model loading and optimization; unavailable on Windows"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path("silero_vad.nnef.tgz")
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument(
        "--benchmark-worker", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.benchmark_worker:
        print(json.dumps(benchmark_worker(args.model, args.iterations)))
        return
    jit_path = importlib.resources.files("silero_vad").joinpath(
        "data/silero_vad.jit"
    )
    report = {
        "jit_sha256": hashlib.sha256(jit_path.read_bytes()).hexdigest(),
        "sample_rate": SAMPLE_RATE,
        "fixture_seed": 42,
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "silero_vad_version": importlib.metadata.version("silero-vad"),
        "torch_version": importlib.metadata.version("torch"),
        "tract_version": importlib.metadata.version("tract"),
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "rtol": RTOL,
        "probability_atol": ATOL,
        "state_atol": STATE_ATOL,
        "chunk_invariance": "bit-exact probabilities and per-frame state",
        "cases": validate(args.model),
    }
    if args.benchmark:
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--benchmark-worker",
                "--model",
                str(args.model.resolve()),
                "--iterations",
                str(args.iterations),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        report["benchmark"] = json.loads(completed.stdout)
    text = json.dumps(report, indent=2)
    if args.report:
        args.report.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
