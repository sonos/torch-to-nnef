"""Framing/state protocol tests without optional model/runtime dependencies."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / "examples/vad/silero-jit/streaming.py"
SPEC = importlib.util.spec_from_file_location("silero_streaming", SCRIPT)
streaming = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(streaming)


class RecordingStep:
    def __init__(self):
        self.inputs = []

    def __call__(self, x, state):
        self.inputs.append((x.copy(), state.copy()))
        return np.array([[state[0, 0, 0]]], np.float32), state + 1


@pytest.mark.parametrize("size", [0, 1, 511, 512, 513, 1024])
def test_exact_frames_and_final_padding(size):
    step = RecordingStep()
    stream = streaming.StreamingVAD(step)
    audio = np.arange(size, dtype=np.float32)
    probs = streaming.run_chunks(stream, audio, (1, 127, 17, 1000))
    assert len(step.inputs) == (size + 511) // 512
    np.testing.assert_array_equal(probs, np.arange(len(probs)))
    if step.inputs:
        frames = np.concatenate([x[0, 64:] for x, _ in step.inputs])
        np.testing.assert_array_equal(frames[:size], audio)
        np.testing.assert_array_equal(frames[size:], 0)
        np.testing.assert_array_equal(step.inputs[0][0][0, :64], 0)
        for index in range(1, len(step.inputs)):
            x, state = step.inputs[index]
            np.testing.assert_array_equal(
                x[0, :64], audio[index * 512 - 64 : index * 512]
            )
            np.testing.assert_array_equal(state, index)


def test_reset_isolates_streams():
    step = RecordingStep()
    stream = streaming.StreamingVAD(step)
    stream.feed(np.ones(1024, np.float32))
    stream.feed(np.ones(17, np.float32))
    stream.reset()
    assert stream.pending.size == 0
    stream.feed(np.zeros(512, np.float32))
    x, state = step.inputs[-1]
    np.testing.assert_array_equal(x, 0)
    np.testing.assert_array_equal(state, 0)


def test_interleaved_streams_keep_separate_state():
    step = RecordingStep()
    first, second = streaming.StreamingVAD(step), streaming.StreamingVAD(step)
    first.feed(np.ones(512, np.float32))
    second.feed(np.full(512, 2, np.float32))
    first.feed(np.full(512, 3, np.float32))
    x, state = step.inputs[-1]
    np.testing.assert_array_equal(x[0, :64], 1)
    np.testing.assert_array_equal(state, 1)
    np.testing.assert_array_equal(second.context, 2)


def test_empty_feed_and_finish_contract():
    step = RecordingStep()
    stream = streaming.StreamingVAD(step)
    assert stream.feed([]).size == 0
    assert stream.finish().size == 0
    assert stream.finish().size == 0
    assert not step.inputs
    with pytest.raises(ValueError, match="stream finished"):
        stream.feed([1])
    stream.reset()
    with pytest.raises(ValueError, match="mono"):
        stream.feed(np.zeros((2, 512)))
