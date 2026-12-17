from copy import deepcopy

import pytest
import torch
from torch import nn

from torch_to_nnef.utils import torch_version

from .utils import (
    TRACT_INFERENCES_TO_TESTS_APPROX,
    cases_torch_can_run,
    check_model_io_test,
)

skipif_sub_torch2 = pytest.mark.skipif(
    condition=torch_version() < "2.0.0",
    reason="torch version need to be >= 1.12.0 to use OffloadedTensor",
)


class LSTMWrapper(nn.Module):
    def __init__(self, nin, nout, n_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(nin, nout, num_layers=n_layers)

    def forward(self, x, c, h):
        states = (h, c)
        y, (hnew, cnew) = self.lstm(x, states)
        return y, hnew, cnew


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_manage_lstm_states(inference_target):
    seqlen = 10
    batch = 16
    inputs = 2
    outputs = 4

    module = LSTMWrapper(inputs, outputs)
    x = torch.rand(seqlen, batch, inputs)

    inference_target = deepcopy(inference_target)
    inference_target.dynamic_axes = {
        "input": {0: "S", 1: "B"},
        "input_state_1": {1: "B"},
        "input_state_2": {1: "B"},
    }
    check_model_io_test(
        model=module,
        test_input=(
            x,
            torch.rand(1, batch, outputs),
            torch.rand(1, batch, outputs),
        ),
        input_names=["input", "input_state_1", "input_state_2"],
        output_names=["output", "output_state_1", "output_state_2"],
        inference_target=inference_target,
    )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_manage_lstm_states_multi_layers(inference_target):
    seqlen = 10
    batch = 16
    inputs = 2
    outputs = 4

    module = LSTMWrapper(inputs, outputs, 3)
    x = torch.rand(seqlen, batch, inputs)

    inference_target = deepcopy(inference_target)
    inference_target.dynamic_axes = {
        "input": {0: "S", 1: "B"},
        "input_state_1": {1: "B"},
        "input_state_2": {1: "B"},
    }

    check_model_io_test(
        model=module,
        test_input=(
            x,
            torch.rand(3, batch, outputs),
            torch.rand(3, batch, outputs),
        ),
        input_names=["input", "input_state_1", "input_state_2"],
        output_names=["output", "output_state_1", "output_state_2"],
        inference_target=inference_target,
    )


def _test_mono_states_rnn(cls, inference_target):
    seqlen = 10
    batch = 16
    inputs = 2
    outputs = 4

    module = cls(inputs, outputs)
    x = torch.rand(seqlen, batch, inputs)

    inference_target = deepcopy(inference_target)
    inference_target.dynamic_axes = {
        "input": {0: "S", 1: "B"},
        "input_state_1": {1: "B"},
    }

    check_model_io_test(
        model=module,
        test_input=(x, torch.rand(1, batch, outputs)),
        input_names=["input", "input_state_1"],
        output_names=["output", "output_state_1"],
        inference_target=inference_target,
    )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_manage_gru_states(inference_target):
    _test_mono_states_rnn(nn.GRU, inference_target)


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_manage_rnn_states(inference_target):
    _test_mono_states_rnn(nn.RNN, inference_target)


class PickHt(nn.Module):
    def __init__(self, nin, nout, n_layers: int = 1, batch_first: bool = True):
        super().__init__()
        self.lstm = nn.LSTM(
            nin,
            nout,
            batch_first=batch_first,
            num_layers=n_layers,
        )

    def forward(self, x):
        _, (ht, _) = self.lstm(x)
        return ht.squeeze(0)


@pytest.mark.parametrize(
    "inference_target", TRACT_INFERENCES_TO_TESTS_APPROX[:1]
)
def test_pick_ht(inference_target):
    seqlen = 10
    batch = 16
    inputs = 2
    outputs = 4

    module = PickHt(inputs, outputs, 1)

    inference_target = deepcopy(inference_target)
    inference_target.dynamic_axes = {
        "i1": {1: "S", 0: "B"},
    }

    check_model_io_test(
        model=module,
        test_input=(torch.rand(batch, seqlen, inputs),),
        input_names=["i1"],
        output_names=["output"],
        inference_target=inference_target,
    )


class EncoderJoin(nn.Module):
    def __init__(self, nin, nout, n_layers: int = 1, batch_first: bool = True):
        super().__init__()
        self.lstm = nn.LSTM(
            nin,
            nout,
            batch_first=batch_first,
            num_layers=n_layers,
        )

    def forward(self, x, y):
        _, (x1, _) = self.lstm(x)
        _, (x2, _) = self.lstm(y)
        return torch.cat([x1[-1], x2[-1]], dim=1)


@skipif_sub_torch2
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_reused_lstm_on_2_inputs(inference_target):
    seqlen = 10
    batch = 16
    inputs = 2
    outputs = 4

    module = EncoderJoin(inputs, outputs, 2)

    inference_target = deepcopy(inference_target)
    inference_target.dynamic_axes = {
        "i1": {1: "S", 0: "B"},
        "i2": {1: "C", 0: "B"},
    }

    check_model_io_test(
        model=module,
        test_input=(
            torch.rand(batch, seqlen, inputs),
            torch.rand(batch, seqlen, inputs),
        ),
        input_names=["i1", "i2"],
        output_names=["output"],
        inference_target=inference_target,
    )


class BidirectionalStates(nn.Module):
    def __init__(self, kind, num_layers, batch_first, proj_size=0):
        super().__init__()
        self.is_lstm = kind.startswith("lstm")
        cls = {"lstm": nn.LSTM, "gru": nn.GRU}.get(kind, nn.RNN)
        kwargs = {"nonlinearity": kind} if cls is nn.RNN else {}
        if proj_size:
            kwargs["proj_size"] = proj_size
        self.rnn = cls(
            3,
            4,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=batch_first,
            **kwargs,
        )

    def forward(self, x, h, c=None):
        if self.is_lstm:
            y, (hn, cn) = self.rnn(x, (h, c))
            return y, hn, cn
        return self.rnn(x, h)


def _bidirectional_states_check(
    kind, num_layers, batch_first, inference_target, proj_size=0
):
    slabs = num_layers * 2

    def sample(time, batch):
        x_shape = (batch, time, 3) if batch_first else (time, batch, 3)
        states = (torch.randn(slabs, batch, proj_size or 4),)
        if kind == "lstm":
            states += (torch.randn(slabs, batch, 4),)
        return (torch.randn(x_shape), *states)

    axes = {
        "input_0": {0: "B", 1: "T"} if batch_first else {0: "T", 1: "B"},
        "input_1": {1: "B"},
    }
    if kind == "lstm":
        axes["input_2"] = {1: "B"}
    inference_target = deepcopy(inference_target)
    inference_target.dynamic_axes = axes
    n_inputs = 3 if kind == "lstm" else 2
    model = BidirectionalStates(kind, num_layers, batch_first, proj_size)
    first, *replays = cases_torch_can_run(
        model, [sample(5, 2), sample(1, 3), sample(9, 1)]
    )
    check_model_io_test(
        model,
        first,
        inference_target,
        input_names=[f"input_{i}" for i in range(n_inputs)],
        output_names=[f"output_{i}" for i in range(n_inputs)],
        replay_inputs=replays,
    )


@pytest.mark.parametrize("kind", ["relu", "tanh", "gru", "lstm"])
@pytest.mark.parametrize("num_layers", [1, 2, 3])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_bidirectional_initial_states(
    kind, num_layers, batch_first, inference_target
):
    _bidirectional_states_check(kind, num_layers, batch_first, inference_target)


class BidirectionalNoStates(nn.Module):
    def __init__(self, kind):
        super().__init__()
        cls = {"lstm": nn.LSTM, "gru": nn.GRU}.get(kind, nn.RNN)
        self.rnn = cls(3, 4, num_layers=2, bidirectional=True)

    def forward(self, x):
        y, state = self.rnn(x)
        if isinstance(state, tuple):
            return (y, *state)
        return y, state


@pytest.mark.parametrize("kind", ["tanh", "gru", "lstm"])
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_bidirectional_zero_initial_states(kind, inference_target):
    """Without `h0`, zero states follow the dynamic batch."""
    inference_target = deepcopy(inference_target)
    inference_target.dynamic_axes = {"input_0": {0: "T", 1: "B"}}
    n_outputs = 3 if kind == "lstm" else 2
    model = BidirectionalNoStates(kind)
    first, *replays = cases_torch_can_run(
        model,
        [
            (torch.randn(5, 2, 3),),
            (torch.randn(1, 3, 3),),
            (torch.randn(9, 1, 3),),
        ],
    )
    check_model_io_test(
        model,
        first,
        inference_target,
        input_names=["input_0"],
        output_names=[f"output_{i}" for i in range(n_outputs)],
        replay_inputs=replays,
    )


@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_bidirectional_projected_lstm(
    num_layers, batch_first, inference_target
):
    _bidirectional_states_check(
        "lstm", num_layers, batch_first, inference_target, proj_size=2
    )
