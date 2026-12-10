"""Preserve dense RNN calls during export instead of unrolling time.

The temporary TorchFunctionMode affects this capture thread only. It leaves
module forwards and PyTorch's global decomposition tables untouched. Private
capture operators are normalized back to ATen before shared NNEF lowering.
"""

from typing import List, Tuple

import torch
from torch.overrides import TorchFunctionMode

from torch_to_nnef.exceptions import T2NErrorNotImplemented


def _register_rnn(name):
    aten_op = getattr(torch.ops.aten, name).input

    @torch.library.custom_op(f"torch_to_nnef_export::{name}", mutates_args=())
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
        return aten_op(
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

    @capture_op.register_fake
    def fake(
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
            raise T2NErrorNotImplemented(
                "export RNN expects dense rank-3 sequence"
            )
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
        output, state = aten_op(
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
        return output.new_empty(shape), state

    return capture_op


_CAPTURE_OPS = {
    torch._VF.rnn_relu: _register_rnn("rnn_relu"),
    torch._VF.rnn_tanh: _register_rnn("rnn_tanh"),
}


class PreserveRNN(TorchFunctionMode):
    """Keep the dense RNN overload opaque to fake-tensor decomposition."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        capture_op = _CAPTURE_OPS.get(func)
        # PackedSequence has a different schema; do not reinterpret it as
        # a dense sequence. It remains on the ordinary export path.
        if (
            capture_op is not None
            and len(args) == 9
            and isinstance(args[2], (tuple, list))
        ):
            return capture_op(*args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))
