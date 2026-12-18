"""Preserve dense RNN calls during export instead of unrolling time.

The temporary TorchFunctionMode affects this capture thread only. It leaves
module forwards and PyTorch's global decomposition tables untouched. Private
capture operators are normalized back to ATen before shared NNEF lowering.
"""

from typing import List, Tuple

import torch
from torch.overrides import TorchFunctionMode

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.op.namespaces import T2N_EXPORT_STARTID


def _fake_recurrent(
    aten_op,
    sequence,
    hx,
    params,
    has_biases,
    num_layers,
    dropout,
    train,
    bidirectional,
    batch_first,
):
    if sequence.ndim != 3:
        raise T2NErrorNotImplemented("export RNN expects dense rank-3 sequence")
    if train and dropout:
        raise T2NErrorNotImplemented(
            "export RNN does not support training dropout"
        )
    time_axis = 1 if batch_first else 0
    torch._check(sequence.shape[time_axis] > 0)
    # Let native fake execution validate parameters/state and infer dtype
    # using a single step. Only time is replaced; no tensor data is read.
    one_step_shape = list(sequence.shape)
    one_step_shape[time_axis] = 1
    output, *states = aten_op(
        sequence.new_empty(one_step_shape),
        hx,
        params,
        has_biases,
        num_layers,
        dropout,
        train,
        bidirectional,
        batch_first,
    )
    shape = list(output.shape)
    shape[time_axis] = sequence.shape[time_axis]
    # Native fake projected LSTM can add a spurious singleton to state shapes.
    # Recurrent outputs have exactly the corresponding input-state shapes.
    initial_states = hx if isinstance(hx, (tuple, list)) else (hx,)
    return (
        output.new_empty(shape),
        *(
            state.new_empty(initial.shape)
            for state, initial in zip(states, initial_states, strict=True)
        ),
    )


def _register_rnn(name):
    aten_op = getattr(torch.ops.aten, name).input

    @torch.library.custom_op(T2N_EXPORT_STARTID + name, mutates_args=())
    def capture_op(
        sequence: torch.Tensor,
        hx: torch.Tensor,
        params: List[torch.Tensor],
        has_biases: bool,
        num_layers: int,
        dropout: float,
        train: bool,
        bidirectional: bool,
        batch_first: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        output, hidden = aten_op(
            sequence,
            hx,
            params,
            has_biases,
            num_layers,
            dropout,
            train,
            bidirectional,
            batch_first,
        )

        return output.contiguous(), hidden.contiguous()

    capture_op.register_fake(lambda *args: _fake_recurrent(aten_op, *args))

    return capture_op


def _capture_lstm(
    sequence: torch.Tensor,
    hx: List[torch.Tensor],
    params: List[torch.Tensor],
    has_biases: bool,
    num_layers: int,
    dropout: float,
    train: bool,
    bidirectional: bool,
    batch_first: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    output, hidden, cell = torch.ops.aten.lstm.input(
        sequence,
        hx,
        params,
        has_biases,
        num_layers,
        dropout,
        train,
        bidirectional,
        batch_first,
    )

    return output.contiguous(), hidden.contiguous(), cell.contiguous()


def _fake_lstm(
    sequence,
    hx,
    params,
    has_biases,
    num_layers,
    dropout,
    train,
    bidirectional,
    batch_first,
):
    directions = num_layers * (2 if bidirectional else 1)
    per_direction = 4 if has_biases else 2
    if len(params) not in (
        directions * per_direction,
        directions * (per_direction + 1),
    ):
        raise T2NErrorNotImplemented("invalid LSTM parameter count")
    return _fake_recurrent(
        torch.ops.aten.lstm.input,
        sequence,
        hx,
        params,
        has_biases,
        num_layers,
        dropout,
        train,
        bidirectional,
        batch_first,
    )


# Doctest collection imports this module even when only JIT is supported.
# Register the export-only bridge only when the custom-op API is available.
_CAPTURE_OPS = {}
if hasattr(torch.library, "custom_op"):
    _lstm_op = torch.library.custom_op(
        T2N_EXPORT_STARTID + "lstm", mutates_args=()
    )(_capture_lstm)
    _lstm_op.register_fake(_fake_lstm)
    _CAPTURE_OPS = {
        torch._VF.gru: _register_rnn("gru"),
        torch._VF.lstm: _lstm_op,
        torch._VF.rnn_relu: _register_rnn("rnn_relu"),
        torch._VF.rnn_tanh: _register_rnn("rnn_tanh"),
    }


class PreserveRNN(TorchFunctionMode):
    """Keep the dense RNN overload opaque to fake-tensor decomposition."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        capture_op = _CAPTURE_OPS.get(func)
        # PackedSequence has a different schema; do not reinterpret it as
        # a dense sequence. It remains on the ordinary export path. Both
        # overloads take 9 arguments and packed LSTM state is a tuple, so
        # use has_biases: dense passes a bool there, packed its params list.
        if (
            capture_op is not None
            and len(args) == 9
            and isinstance(args[3], bool)
        ):
            return capture_op(*args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))
