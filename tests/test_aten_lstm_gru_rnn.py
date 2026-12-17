"""Tests for the aten-level RNN handlers.

After Phase 6 the canonical NNEF emission lives in `op/aten/rnn.py`. The
module-level extractors are thin shims that delegate to the same free
functions, so existing `test_rnn_advanced.py` byte-equivalence tests
also exercise this path. Here we verify:

- The aten registry exposes `lstm`, `gru`, `rnn_tanh`, `rnn_relu`.
- The adapter classes correctly map an aten op's flat
  `params: Tensor[]` argument back to the named-attribute interface
  the per-variant `tensor_params` reads from.

Traced `nn.LSTM` / `nn.GRU` / `nn.RNN` modules go through the
module-level extractors, so the aten handlers fire on functional
`torch._VF.lstm` / `gru` / `rnn_*` calls inside a traced module. The
end-to-end tests below export such calls and check them against tract.
"""

from copy import deepcopy

import pytest
import torch
from torch import nn

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.op.aten import aten_ops_registry
from torch_to_nnef.op.aten.rnn import (
    _GRUAtenAdapter,
    _LSTMAtenAdapter,
    _RNNAtenAdapter,
)

from .utils import (
    TRACT_INFERENCES_TO_TESTS_APPROX,
    check_model_io_test,
    skip_if_torch_lstm_batch_one_broken,
)


def test_aten_rnn_handlers_registered():
    for name in ("lstm", "gru", "rnn_tanh", "rnn_relu"):
        fn = aten_ops_registry.get(name)
        assert callable(fn), name


def test_lstm_adapter_unidirectional_with_biases():
    """Layout: per layer-direction `[w_ih, w_hh, b_ih, b_hh]`.

    Single-direction, 2-layer with biases: 8 tensors total.
    """
    in_size, hidden, num_layers = 5, 7, 2
    cell = nn.LSTM(in_size, hidden, num_layers=num_layers, bias=True)
    flat = []
    for layer in range(num_layers):
        flat.extend(
            [
                getattr(cell, f"weight_ih_l{layer}").detach(),
                getattr(cell, f"weight_hh_l{layer}").detach(),
                getattr(cell, f"bias_ih_l{layer}").detach(),
                getattr(cell, f"bias_hh_l{layer}").detach(),
            ]
        )
    adapter = _LSTMAtenAdapter(
        params_tensors=flat,
        has_biases=True,
        num_layers=num_layers,
        bidirectional=False,
        batch_first=False,
        base_name="t",
    )
    assert adapter.hidden_size == hidden
    assert adapter.num_layers == num_layers
    assert adapter.bidirectional is False
    for layer in range(num_layers):
        assert torch.equal(
            getattr(adapter, f"weight_ih_l{layer}"),
            getattr(cell, f"weight_ih_l{layer}"),
        )
        assert torch.equal(
            getattr(adapter, f"bias_hh_l{layer}"),
            getattr(cell, f"bias_hh_l{layer}"),
        )


def test_lstm_adapter_bidirectional_no_biases():
    """No biases: 2 tensors per direction. Bidirectional doubles per layer."""
    in_size, hidden, num_layers = 4, 6, 1
    cell = nn.LSTM(
        in_size, hidden, num_layers=num_layers, bias=False, bidirectional=True
    )
    flat = [
        cell.weight_ih_l0.detach(),
        cell.weight_hh_l0.detach(),
        cell.weight_ih_l0_reverse.detach(),
        cell.weight_hh_l0_reverse.detach(),
    ]
    adapter = _LSTMAtenAdapter(
        params_tensors=flat,
        has_biases=False,
        num_layers=num_layers,
        bidirectional=True,
        batch_first=False,
        base_name="t",
    )
    assert adapter.hidden_size == hidden
    assert adapter.bidirectional is True
    assert torch.equal(adapter.weight_ih_l0, cell.weight_ih_l0)
    assert torch.equal(adapter.weight_hh_l0_reverse, cell.weight_hh_l0_reverse)
    assert not hasattr(adapter, "bias_ih_l0")


def test_gru_adapter_recovers_hidden_size():
    """GRU `weight_ih_l0` is `(3*H, I)` so adapter divides by 3."""
    in_size, hidden = 4, 9
    cell = nn.GRU(in_size, hidden, num_layers=1, bias=True)
    flat = [
        cell.weight_ih_l0.detach(),
        cell.weight_hh_l0.detach(),
        cell.bias_ih_l0.detach(),
        cell.bias_hh_l0.detach(),
    ]
    adapter = _GRUAtenAdapter(
        params_tensors=flat,
        has_biases=True,
        num_layers=1,
        bidirectional=False,
        batch_first=False,
        base_name="t",
    )
    assert adapter.hidden_size == hidden
    assert adapter.weight_ih_l0.shape == (3 * hidden, in_size)


def test_rnn_adapter_recovers_hidden_size_and_nonlinearity():
    """RNN `weight_ih_l0` is `(H, I)`."""
    in_size, hidden = 4, 11
    cell = nn.RNN(in_size, hidden, num_layers=1, bias=True, nonlinearity="relu")
    flat = [
        cell.weight_ih_l0.detach(),
        cell.weight_hh_l0.detach(),
        cell.bias_ih_l0.detach(),
        cell.bias_hh_l0.detach(),
    ]
    adapter = _RNNAtenAdapter(
        params_tensors=flat,
        has_biases=True,
        num_layers=1,
        bidirectional=False,
        batch_first=False,
        base_name="t",
        nonlinearity="relu",
    )
    assert adapter.hidden_size == hidden
    assert adapter.nonlinearity == "relu"
    assert adapter.weight_ih_l0.shape == (hidden, in_size)


def test_lstm_adapter_bidirectional_projection():
    """Projected LSTM: `weight_hr` closes each direction's slab."""
    cell = nn.LSTM(3, 4, num_layers=2, bidirectional=True, proj_size=2)
    adapter = _LSTMAtenAdapter(
        params_tensors=[t.detach() for t in cell._flat_weights],
        has_biases=True,
        num_layers=2,
        bidirectional=True,
        batch_first=False,
        base_name="t",
    )
    assert adapter.hidden_size == 4
    assert adapter.proj_size == 2
    for suffix in ("0", "0_reverse", "1", "1_reverse"):
        for name in ("weight_ih", "weight_hr"):
            assert torch.equal(
                getattr(adapter, f"{name}_l{suffix}"),
                getattr(cell, f"{name}_l{suffix}"),
            )


def test_gru_adapter_rejects_extra_params():
    """A params list that does not match the layout must not be sliced."""
    cell = nn.GRU(4, 5, num_layers=1, bias=True)
    flat = [t.detach() for t in cell._flat_weights]
    with pytest.raises(T2NErrorNotImplemented):
        _GRUAtenAdapter(
            params_tensors=[*flat, flat[0]],
            has_biases=True,
            num_layers=1,
            bidirectional=False,
            batch_first=False,
            base_name="t",
        )


class FunctionalRecurrent(nn.Module):
    """Call `torch._VF` directly so tracing records `aten::<kind>`."""

    def __init__(
        self,
        kind,
        proj_size=0,
        num_layers=2,
        bidirectional=True,
        bias=True,
        batch_first=False,
        dropout=0.0,
    ):
        super().__init__()
        self.kind = kind
        # train=False: dropout is recorded but inactive, as in eval mode.
        self.args = (
            bias,
            num_layers,
            dropout,
            False,
            bidirectional,
            batch_first,
        )
        cls = {"lstm": nn.LSTM, "gru": nn.GRU}.get(kind, nn.RNN)
        kwargs = {"proj_size": proj_size} if proj_size else {}
        if cls is nn.RNN:
            kwargs["nonlinearity"] = kind.removeprefix("rnn_")
        self.rnn = cls(
            3,
            4,
            num_layers=num_layers,
            bidirectional=bidirectional,
            bias=bias,
            **kwargs,
        )

    def forward(self, x, h, c=None):
        weights = self.rnn._flat_weights
        if self.kind == "lstm":
            y, hn, cn = torch._VF.lstm(x, (h, c), weights, *self.args)
            return y, hn, cn
        y, hn = getattr(torch._VF, self.kind)(x, h, weights, *self.args)
        return y, hn


@pytest.mark.parametrize(
    "kind,proj_size,num_layers,bidirectional,bias,batch_first,dropout",
    [
        ("rnn_tanh", 0, 2, True, True, False, 0.0),
        ("rnn_relu", 0, 2, True, True, False, 0.0),
        ("gru", 0, 2, True, True, False, 0.0),
        ("lstm", 0, 2, True, True, False, 0.0),
        ("lstm", 2, 2, True, True, False, 0.0),
        ("lstm", 2, 1, False, True, False, 0.0),
        ("lstm", 2, 2, True, False, False, 0.0),
        ("lstm", 2, 1, False, False, False, 0.0),
        ("lstm", 2, 2, True, True, True, 0.5),
        ("gru", 0, 3, True, False, True, 0.0),
        ("rnn_relu", 0, 2, True, True, True, 0.2),
    ],
)
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_aten_bidirectional_multi_layer_states(
    kind,
    proj_size,
    num_layers,
    bidirectional,
    bias,
    batch_first,
    dropout,
    inference_target,
):
    if kind == "lstm":
        skip_if_torch_lstm_batch_one_broken()
    states = num_layers * (2 if bidirectional else 1)

    def sample(time, batch):
        inputs = (
            torch.randn(batch, time, 3)
            if batch_first
            else torch.randn(time, batch, 3),
            torch.randn(states, batch, proj_size or 4),
        )
        if kind == "lstm":
            inputs += (torch.randn(states, batch, 4),)
        return inputs

    inputs = sample(5, 2)
    names = [f"input_{i}" for i in range(len(inputs))]
    inference_target = deepcopy(inference_target)
    inference_target.dynamic_axes = {
        name: ({0: "B", 1: "T"} if batch_first else {0: "T", 1: "B"})
        if not i
        else {1: "B"}
        for i, name in enumerate(names)
    }
    check_model_io_test(
        FunctionalRecurrent(
            kind,
            proj_size,
            num_layers,
            bidirectional,
            bias,
            batch_first,
            dropout,
        ),
        inputs,
        inference_target,
        input_names=names,
        output_names=[f"output_{i}" for i in range(len(inputs))],
        replay_inputs=[sample(1, 3), sample(8, 1)],
    )
