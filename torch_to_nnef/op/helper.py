import logging
import string
import typing as T

import nnef
import numpy as np
import torch
from nnef_tools.model import Graph as NGraph
from nnef_tools.model import Operation as NOperation
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.dtypes import (
    NUMPY_TO_TORCH_DTYPE,
    TORCH_DTYPE_TO_TRACT_STR,
    TORCH_TO_NUMPY_DTYPE,
    is_quantized_dtype,
    numpy_dtype_to_tract_str,
    str_to_torch_dtype,
    torch_to_numpy,
)
from torch_to_nnef.exceptions import (
    T2NErrorConsistency,
    T2NErrorMissingOpEmitter,
    T2NErrorNotImplemented,
)
from torch_to_nnef.inference_target.tract import TractNNEF
from torch_to_nnef.tensor import OpaqueTensorRef, QTensor
from torch_to_nnef.tensor.offload import OffloadedTensor
from torch_to_nnef.torch_graph import (
    Data,
    FixedTensorList,
    PythonConstant,
    TensorVariable,
)
from torch_to_nnef.torch_graph.ir_data import cleanup_data_name
from torch_to_nnef.torch_graph.ir_op import TorchOp
from torch_to_nnef.torch_graph.torch_const import (
    ATEN_NAMESPACE,
    QUANTIZED_NAMESPACE,
)
from torch_to_nnef.utils import torch_version

LOGGER = logging.getLogger(__name__)

# dtypes crossed by `tests/test_mix_dtypes.py`; operand promotion itself
# follows `torch.result_type` (see `_implicits_input_casting`).
DTYPES_EXPECTED_IMPLICIT_CAST_ORDER = [
    torch.float64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
]
TRACT_STR_TO_NUMPY_DTYPE = {
    v: TORCH_TO_NUMPY_DTYPE[k] for k, v in TORCH_DTYPE_TO_TRACT_STR.items()
}
OPS_IMPLICIT_CAST_BY_OUTPUT_DTYPE = [
    # Binary arithmetic: PyTorch promotes (int + float -> float) but
    # NNEF requires matching dtypes. Cast every input to the trace's
    # recorded output dtype.
    "mul",
    "div",
    "add",
    "sub",
    "rsub",
    "pow",
    # Binary mathematical (float-result) ops -- same dtype-mismatch
    # pattern as the arithmetic ops above; `atan2(int, float) -> float`
    # in PyTorch, so cast int inputs up to match.
    "atan2",
    # Float-result unary ops: `sqrt(int_tensor) -> float_tensor` etc.
    # under PyTorch semantics. Adding them here means every emit of
    # these NNEF op names gets the input cast for free, regardless of
    # which handler emitted it (drops the per-handler `promote_if_
    # int_to_float` calls).
    "sqrt",
    "rsqrt",
    "log",
    "log2",
    "log1p",
    "exp",
    "expm1",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "sigmoid",
    "rcp",
    "recip",
]
OPS_IMPLICIT_CAST_CONSISTENT_INPS = [
    "ne",
    "ge",
    "le",
    "gt",
    "eq",
    "lt",
    "max",
    "min",
]

OPS_IMPLICIT_CAST_BINARY = [
    "and",
    "or",
    "xor",
]


# NTensor attribute holding the Python number a constant tensor was built
# from: PyTorch promotes such scalars by kind (bool, int, float), not dtype.
PYTHON_SCALAR_ATTR = "t2n_python_scalar"


def _is_python_scalar(value) -> bool:
    return isinstance(value, (bool, int, float))


def _mark_python_scalar(nnef_tensor: NTensor, value) -> NTensor:
    if _is_python_scalar(value):
        setattr(nnef_tensor, PYTHON_SCALAR_ATTR, value)
    return nnef_tensor


def _promoted_operand_dtype(node, inputs):
    """Apply PyTorch promotion, preserving tensor ranks and Python scalars."""
    # Match operands to Python scalars by tensor marker or NNEF name, not by
    # position: an emitter may pass intermediates or reorder operands.
    python_scalars = {
        _.export_name: _.data
        for _ in node.inputs
        if isinstance(_, PythonConstant) and _is_python_scalar(_.data)
    }
    operands = []
    for inp in inputs:
        if hasattr(inp, PYTHON_SCALAR_ATTR):
            operands.append(getattr(inp, PYTHON_SCALAR_ATTR))
        elif inp.name in python_scalars:
            operands.append(python_scalars[inp.name])
        else:
            np_dtype = None if inp.dtype is None else np.dtype(inp.dtype).type
            if np_dtype not in NUMPY_TO_TORCH_DTYPE:
                raise T2NErrorConsistency(
                    f"can not promote operand {inp.name!r} of "
                    f"{node.outputs[0].export_name!r}: dtype {inp.dtype} "
                    "is unset or unknown"
                )
            operands.append(
                torch.empty(
                    # unknown shape: dimensional, the common case
                    ()
                    if inp.shape is not None and len(inp.shape) == 0
                    else (0,),
                    dtype=NUMPY_TO_TORCH_DTYPE[np_dtype],
                )
            )
    return TORCH_TO_NUMPY_DTYPE[torch.result_type(*operands)]


class OpRegistry:
    def __init__(self, torch_mod_id: str):
        self.torch_mod_id = torch_mod_id
        self._registry: T.Dict[
            str, T.Callable[..., T.Optional[T.List[str]]]
        ] = {}

    def register(self, torch_op_ids: T.Optional[T.List[str]] = None):
        """By default we take the name of the function if not specified."""

        def wrapper(decorated):
            nonlocal torch_op_ids
            if torch_op_ids is None:
                torch_op_ids = [decorated.__name__]
            for torch_id in torch_op_ids:
                assert torch_id not in self._registry, (
                    f"'{torch_id}' already in registry"
                )
                self._registry[torch_id] = decorated
            if not decorated.__doc__:
                ops_str = ", ".join(
                    f"'{self.torch_mod_id}:{o}'" for o in torch_op_ids
                )
                decorated.__doc__ = f"Map PyTorch: {ops_str} to NNEF"
                decorated._auto_gen_doc = True
            else:
                decorated._auto_gen_doc = False
            return decorated

        return wrapper

    def get(self, name: str):
        try:
            return self._registry[name]
        except KeyError as exp:
            # Narrower than `T2NErrorNotImplemented`, which an emitter
            # also raises when it exists but refuses a configuration.
            # This one means the operator has no translation at all.
            raise T2NErrorMissingOpEmitter(
                f"'{name}' operator as not yet "
                "been translated to NNEF or registred"
            ) from exp

    def __add__(self, other: "OpRegistry"):
        new = OpRegistry(self.torch_mod_id)
        if self.torch_mod_id != other.torch_mod_id:
            raise T2NErrorConsistency(
                "try to group different torch_mod:"
                f"{self.torch_mod_id} != {other.torch_mod_id}"
            )
        new._registry = self._registry.copy()
        common_keys = set(new._registry.keys()).intersection(
            other._registry.keys()
        )
        assert len(common_keys) == 0, common_keys
        new._registry.update(other._registry.copy())
        return new


class AtenOpRegistry(OpRegistry):
    def __init__(self):
        super().__init__(torch_mod_id=ATEN_NAMESPACE)


class QuantizedOpRegistry(OpRegistry):
    def __init__(self):
        super().__init__(torch_mod_id=QUANTIZED_NAMESPACE)


def add_nnef_operation(
    graph: NGraph,
    inputs: T.Optional[T.Tuple[NTensor]],
    *args,
    force_consistent_inputs_shapes: bool = True,
    **kwargs,
):
    if (
        isinstance(inputs, (list, tuple))
        and len(inputs) >= 2
        and force_consistent_inputs_shapes
    ):
        outputs = kwargs["outputs"]
        op_type = kwargs["type"]
        inputs = maybe_align_inputs_ranks(graph, inputs, outputs, op_type)  # type: ignore
    kwargs["graph"] = graph
    kwargs["inputs"] = inputs
    return NOperation(*args, **kwargs)


def nnef_tensor_from_tv(g: NGraph, name: str, node: TensorVariable):
    assert isinstance(node, TensorVariable)
    quant = None
    if node.quant and "shape" not in name:
        np_dtype = TORCH_TO_NUMPY_DTYPE[node.dtype]
        quant = {
            "scale": node.quant["scale"],
            "zero_point": node.quant["zero_point"],
            "bits": np_dtype().nbytes * 8,
            "signed": np.issubdtype(np_dtype, np.signedinteger),
            "symmetric": False,
            "op-name": "zero_point_linear_quantize",
        }
    return NTensor(g, name, dtype=node.np_dtype, shape=node.shape, quant=quant)


def add_tensor_variable_node_as_nnef_tensor(
    g: NGraph,
    node: TensorVariable,
    name_to_tensor: T.Dict[str, NTensor],
    name_suffix: str = "",
    prevent_variable: bool = False,
    force_full_output_tensor_name: T.Optional[str] = None,
) -> NTensor:
    """Create NNEF tensor and register in graph from torch_graph.Data node.

    It automatically adds variable if node is a torch tensor is associated
    (it avoids bloating nnef graph file with matrix values)

    """
    if force_full_output_tensor_name:
        name = force_full_output_tensor_name
    else:
        name = node.export_name
        if name_suffix:
            name += f"_{name_suffix}"

    if isinstance(node, PythonConstant):
        node = node.into_tensor_variable()
    nnef_tensor_ref = nnef_tensor_from_tv(g, name, node=node)
    if node.data is not None:
        if isinstance(node.data, OpaqueTensorRef):
            node.set_data(node.data.opaque_tensor)

        if isinstance(node.data, QTensor) or (
            isinstance(node.data, OffloadedTensor)
            and issubclass(node.data.offloaded_tensor_type, QTensor)
        ):
            # main assign to allow corect dump
            nnef_tensor_ref.qtensor = node.data
            add_nnef_operation(
                graph=g,
                type="variable",
                inputs=None,
                outputs=nnef_tensor_ref,
                attribs={
                    "custom_datatype": "quant_tensor",
                    "label": node.data.nnef_name or nnef_tensor_ref.name,
                    "shape": list(nnef_tensor_ref.shape),
                },
            )
        else:
            nnef_tensor_ref.data = node.data
            nnef_tensor_ref.shape = tuple(node.data.shape)

            # pylint: disable-next=too-many-boolean-expressions
            if not prevent_variable and (
                len(node.data.shape) > 1
                or node.data.numel() == 0
                or node.data.numel() > 1
                or (
                    nnef_tensor_ref.data.numel() == 1
                    and "e" in str(nnef_tensor_ref.data.item())
                )
                or (  # special dtype need to avoid dtype undefined
                    # in NNEF graph
                    node.dtype
                    in [
                        torch.int16,
                        # torch.int64, # avoid for tract that create
                        # confusion with TDim
                        torch.float16,
                        torch.bfloat16,
                        torch.float64,
                    ]
                )
            ):
                add_nnef_operation(
                    graph=g,
                    type="variable",
                    inputs=None,
                    outputs=nnef_tensor_ref,
                    attribs={
                        "label": getattr(node.data, "nnef_name", None)
                        or nnef_tensor_ref.name,
                        "shape": list(nnef_tensor_ref.shape),
                        "dtype": nnef_tensor_ref.dtype,
                    },
                )

    name_to_tensor[name] = nnef_tensor_ref
    return nnef_tensor_ref


def _is_view_tagged_complex_nnef(nnef_tensor) -> bool:
    """Mirror of t2n IR's view-tagged complex check at the NNEF tensor level."""
    if not hasattr(nnef_tensor, "shape") or not hasattr(nnef_tensor, "dtype"):
        return False
    try:
        is_complex = np.issubdtype(nnef_tensor.dtype, np.complexfloating)
    except TypeError:
        return False
    return (
        is_complex
        and len(nnef_tensor.shape) >= 2
        and nnef_tensor.shape[-1] == 2
    )


def maybe_align_inputs_ranks(
    g: NGraph,
    inputs: T.Sequence[NTensor],
    outputs: T.Sequence[NTensor],
    op_type: str,
) -> T.Sequence[NTensor]:
    """Ensure consistent rank between inputs and outputs with regard to spec.

    - May unsqueeze at 0 rank n time to align inputs

    This is done at export time and not inference time because:
    - inference implementation may use 1 dim expansion from left to right
    like Tract or Tensorflow
    instead of PyTorch expansion which happen in opposite direction.

    """
    # If any input is a view-tagged complex tensor (trailing-2 axis
    # carrying re/im), the real-valued co-inputs need a trailing-1 axis
    # so their logical axes align with the complex's logical axes
    # before the regular left-aligned rank padding kicks in. Otherwise
    # element-wise ops like `mul`, `add`, `div` mis-broadcast the
    # complex tensor's freq / time axes against the real tensor's
    # storage axes.
    any_complex_view_tagged = any(
        _is_view_tagged_complex_nnef(t) for t in inputs
    )
    if any_complex_view_tagged:
        inputs_list = list(inputs)
        for idx, t in enumerate(inputs_list):
            if _is_view_tagged_complex_nnef(t):
                continue
            # Fail-fast on the latent foot-gun: a real co-input whose
            # last axis is already 2 is ambiguous -- we can't tell
            # whether the user meant the 2 to broadcast against the
            # complex's logical axes or against the (re, imag) pair
            # itself. The trailing-1 unsqueeze below would silently
            # mis-broadcast in the former case. Force the user to be
            # explicit (manually unsqueeze or reshape) before the op.
            if (
                isinstance(t.shape, (list, tuple))
                and len(t.shape) >= 1
                and t.shape[-1] == 2
            ):
                raise T2NErrorNotImplemented(
                    f"{op_type}: real input {t.name!r} ends in a length-2 "
                    "axis while another input is view-tagged complex. The "
                    "auto-aligner cannot tell whether the trailing 2 is a "
                    "logical axis or t2n's complex pair; unsqueeze / reshape "
                    "the real input explicitly before this op."
                )
            # Real co-input: append a trailing-1 axis.
            new_shape = list(t.shape) + [1]
            aligned = NTensor(
                g,
                name=f"{t.name}_complex_align",
                dtype=t.dtype,
                shape=tuple(new_shape),
            )
            NOperation(
                g,
                type="unsqueeze",
                attribs={"axes": [len(t.shape)]},
                inputs=t,
                outputs=aligned,
            )
            inputs_list[idx] = aligned
        inputs = inputs_list if isinstance(inputs, list) else tuple(inputs_list)
    tensors_ranks = [len(_.shape) for _ in inputs]
    if len(set(tensors_ranks)) > 1:
        all_inputs_shapes_are_scalar_like = all(
            rank == 0 or all(d == 1 for d in inputs[idx].shape)
            for idx, rank in enumerate(tensors_ranks)
        )
        if all_inputs_shapes_are_scalar_like and all(
            len(_.shape) == 0 for _ in outputs
        ):
            # auto squeeze useless dims
            new_inputs = []
            for nnef_tensor in inputs:
                if len(nnef_tensor.shape) > 0:
                    squeeze_axes = [0] * len(nnef_tensor.shape)
                    output_nnef_tensor = NTensor(
                        g,
                        name=f"{nnef_tensor.name}_aligned_rank_reduced",
                        dtype=nnef_tensor.dtype,
                        shape=tuple([]),
                    )
                    NOperation(
                        g,
                        type="squeeze",
                        attribs={"axes": squeeze_axes},
                        inputs=nnef_tensor,
                        outputs=output_nnef_tensor,
                    )
                    nnef_tensor = output_nnef_tensor
                new_inputs.append(nnef_tensor)
        else:
            # auto unsqueeze missing dims
            reference_rank = max(tensors_ranks)
            new_inputs = []
            for nnef_tensor in inputs:
                original_rank = len(nnef_tensor.shape)
                missing_dims = reference_rank - original_rank
                if missing_dims > 0 and (
                    nnef_tensor.data is None or nnef_tensor.data.size != 1
                ):
                    new_shape = list(nnef_tensor.shape)
                    new_shape = ([1] * missing_dims) + new_shape
                    # NNEF ``unsqueeze`` expects each entry of ``axes`` to be a
                    # distinct *output* axis position; ``[0] * missing_dims``
                    # collides under tract's optimised pipeline, leaving a
                    # 1D shape masquerading as a 2D one and tripping the
                    # downstream "Clashing resolution" check.
                    unsqueeze_axes = list(range(missing_dims))

                    # print(nnef_tensor.name, nnef_tensor.dtype)
                    output_nnef_tensor = NTensor(
                        g,
                        name=f"{nnef_tensor.name}_aligned_rank_expanded",
                        dtype=nnef_tensor.dtype,
                        shape=tuple(new_shape),
                    )
                    NOperation(
                        g,
                        type="unsqueeze",
                        attribs={"axes": unsqueeze_axes},
                        inputs=nnef_tensor,
                        outputs=output_nnef_tensor,
                    )
                    nnef_tensor = output_nnef_tensor
                new_inputs.append(nnef_tensor)
        inputs = new_inputs if isinstance(inputs, list) else tuple(new_inputs)
    return inputs


def get_or_add_tensor_variable_in_nnef(
    g, node, name_to_tensor, name_suffix: str = "", **kwargs
) -> NTensor:
    name = node.export_name
    if name_suffix:
        name += f"_{name_suffix}"

    kwargs["name_suffix"] = name_suffix
    if hasattr(node.data, "nnef_name") and not kwargs.get(
        "force_full_output_tensor_name", ""
    ):
        name = cleanup_data_name(node.data.nnef_name)
        if name[0] in string.digits:  # avoid var name issue
            name = f"_{name}"
        del kwargs["name_suffix"]
        node.name = name

    if name not in name_to_tensor:
        python_value = None
        if isinstance(node, PythonConstant):
            python_value = node.data
            node = node.into_tensor_variable()
        add_tensor_variable_node_as_nnef_tensor(
            g, node, name_to_tensor, **kwargs
        )
        _mark_python_scalar(name_to_tensor[name], python_value)
    return name_to_tensor[name]


def add_single_output_op(
    g: NGraph,
    node,
    name_to_tensor,
    nnef_op_type: str,
    inputs: T.Union[NTensor, T.Sequence[NTensor]],
    attrs: T.Optional[T.Dict[str, T.Any]] = None,
    ensure_tuple: bool = True,
    output_tensor_name_suffix: str = "",
    pass_quantization_params: bool = False,
    force_full_output_tensor_name: T.Optional[str] = None,
    force_consistent_inputs_shapes: bool = True,
) -> NTensor:
    assert len(node.outputs) == 1
    out = add_tensor_variable_node_as_nnef_tensor(
        g,
        node.outputs[0],
        name_to_tensor,
        name_suffix=output_tensor_name_suffix,
        prevent_variable=True,
        force_full_output_tensor_name=force_full_output_tensor_name,
    )
    if isinstance(inputs, list) and ensure_tuple:
        inputs = tuple(inputs)

    cast_and_add_nnef_operation(
        name_to_tensor=name_to_tensor,
        graph=g,
        type=nnef_op_type,
        inputs=inputs,
        outputs=tuple([out]),
        attribs=attrs or {},
        force_consistent_inputs_shapes=force_consistent_inputs_shapes,
    )
    if pass_quantization_params:
        input_quants = (
            inputs if isinstance(inputs, NTensor) else inputs[0]
        ).quant
        if input_quants:
            out.quant = input_quants
    return out


def pick_axis(input_node, rank: int) -> int:
    """Enforce that axis, axes ect does contains only positive values."""
    if rank >= 0:
        return rank
    if isinstance(input_node, FixedTensorList):
        base_rank = len(input_node.data)
    else:
        base_rank = input_node.rank
        # Complex IR tensors are uniformly view-tagged (storage rank =
        # logical_rank + 1, trailing axis = 2; see
        # `TorchToNGraphExtractor.build_nnef_graph`). PyTorch's negative
        # dims index the logical view, so resolve `-1` against
        # `rank - 1` rather than the trailing (re, imag) axis.
        if getattr(input_node, "dtype", None) in (
            torch.complex64,
            torch.complex128,
        ):
            base_rank -= 1
    return base_rank + rank


def pick_index_in_axis(
    input_node, rank: int, index: int, check_is_positive: bool = True
) -> int:
    """Enforce that index in axis does contains only values within bounds.

    Because in case of tract out of bound is not supported !

    """
    if not isinstance(index, int) and not (
        isinstance(index, float) and index.is_integer()
    ):
        if not isinstance(index, torch.Tensor):
            raise T2NErrorNotImplemented(type(index))
        index = index.tolist()
    if index >= 0:
        return index
    new_index = input_node.shape[rank] + index
    if check_is_positive:
        assert new_index >= 0, new_index
    return int(new_index)


def unary_output_op_without_attr(
    nnef_op_type: str, g, node, name_to_tensor, null_ref, **kwargs
):
    add_single_output_op(
        g,
        node,
        name_to_tensor,
        nnef_op_type=nnef_op_type,
        inputs=[
            (
                get_or_add_tensor_variable_in_nnef(g, _, name_to_tensor)
                if _ and not (isinstance(_.data, str) and _.data == "none")
                else null_ref
            )
            for _ in node.inputs
        ],
    )


def unary_input_output_op_with_constant(nnef_op_type, **kwargs):
    # avoid unpacking then repacking {
    g = kwargs["g"]
    node = kwargs["node"]
    name_to_tensor = kwargs["name_to_tensor"]
    # }
    for const in node.inputs[1:]:
        if isinstance(const, PythonConstant):
            data = np.array(const.data)
        elif const.data is None:
            if const.export_name not in name_to_tensor:
                raise T2NErrorConsistency(
                    f"constant {const.export_name!r} of "
                    f"{node.outputs[0].export_name!r} has no data and is "
                    "not produced in the graph"
                )
            # computed in the graph: already an NNEF tensor, no literal.
            continue
        elif const.data.dtype == torch.bfloat16:
            # no typed bf16 literal in NNEF: emitted as a variable instead
            continue
        else:
            data = torch_to_numpy(const.data)
        nptype = data.dtype.type

        name_to_tensor[const.export_name] = NTensor(
            g,
            const.export_name,
            data=data,
            dtype=nptype,
            shape=data.shape,
        )
    return unary_output_op_without_attr(nnef_op_type, **kwargs)


def _prevent_raw_number_with_e_notation(
    g,
    name_to_tensor,
    value,
    python_number: bool = True,
    torch_dtype: T.Optional[torch.dtype] = None,
):
    if (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and "e" in str(value)
    ):
        # create a tensor to avoid issue with number formatting
        # containing exp notation 'e'
        nvalue = (
            torch.from_numpy(np.array(value))
            if torch_dtype is None
            else torch.tensor(value, dtype=torch_dtype)
        )
        var_name = f"var_{str(value).replace('.', '_').replace('+', 'p')}"
        if not python_number:
            # read from a 0-dim tensor: keeps tensor promotion rules, so it
            # must not share (and be marked as) the Python scalar constant,
            # nor a same value constant of another dtype
            var_name += f"_t_{TORCH_DTYPE_TO_TRACT_STR[nvalue.dtype]}"
        nnef_tensor = get_or_add_tensor_variable_in_nnef(
            g,
            TensorVariable(
                name=var_name,
                data=nvalue,
                shape=list(nvalue.shape),
                dtype=nvalue.dtype,
            ),
            name_to_tensor,
        )
        if python_number:
            # a real Python number: promoted as a weak scalar
            _mark_python_scalar(nnef_tensor, value)
        return nnef.Identifier(nnef_tensor.name)
    return value


def cast_inputs_and_attrs(inputs, attrs, g, name_to_tensor):
    """Catch input or attr that would still be torch_graph values into NNEF."""
    casted_inputs = []
    casted_attrs = {}

    def cast(value):  # pylint: disable=too-many-return-statements
        if isinstance(value, (int, str, float, NTensor)):
            return _prevent_raw_number_with_e_notation(g, name_to_tensor, value)
        if isinstance(value, TensorVariable):
            return nnef.Identifier(
                get_or_add_tensor_variable_in_nnef(
                    g, value, name_to_tensor
                ).name
            )
        if isinstance(value, PythonConstant):
            return value.data
        if isinstance(value, list):
            return [cast(v) for v in value]
        if isinstance(value, tuple):
            return tuple(cast(v) for v in value)
        if value in list(NUMPY_TO_TORCH_DTYPE):
            return value
        if isinstance(value, torch.Tensor):
            nvalue = torch_to_numpy(value)
            if nvalue.shape == ():
                nvalue = nvalue.tolist()
            return _prevent_raw_number_with_e_notation(
                g,
                name_to_tensor,
                nvalue,
                python_number=False,
                torch_dtype=value.dtype,
            )
        raise T2NErrorNotImplemented(
            f"Wrong {value} value of type: {type(value)}"
        )

    if isinstance(inputs, (tuple, list)):
        for inp in inputs:
            casted_inputs.append(cast(inp))
        casted_inputs = tuple(casted_inputs)

        if isinstance(inputs, list):  # some case need list of args as 1st arg
            casted_inputs = list(inputs)
    else:
        casted_inputs = cast(inputs)

    if attrs:
        for attr_name, attr_value in attrs.items():
            casted_attrs[attr_name] = cast(attr_value)

    return casted_inputs, casted_attrs


def cast_and_add_nnef_operation(name_to_tensor: str, **kwargs):
    """Ensure to cast parameters before adding operation to NNEF graph."""
    kwargs["inputs"], kwargs["attribs"] = cast_inputs_and_attrs(
        kwargs["inputs"],
        kwargs["attribs"],
        kwargs["graph"],
        name_to_tensor,
    )
    return add_nnef_operation(**kwargs)


def add_multi_output_op(
    g: NGraph,
    node,
    name_to_tensor,
    nnef_op_type,
    inputs: T.Sequence[NTensor],
    attrs=None,
    ensure_tuple=True,
    output_tensor_name_suffix: str = "",
    force_consistent_inputs_shapes: bool = True,
):
    if len(node.outputs) == 1:
        LOGGER.debug(
            "Obverved multi to be single output "
            "(which may be normal depending on graph)"
        )
    output_tensors = []
    for out_node in node.outputs:
        out = add_tensor_variable_node_as_nnef_tensor(
            g,
            out_node,
            name_to_tensor,
            name_suffix=output_tensor_name_suffix,
            prevent_variable=True,
        )
        output_tensors.append(out)

    if isinstance(inputs, list) and ensure_tuple:
        inputs = tuple(inputs)
    cast_and_add_nnef_operation(
        name_to_tensor=name_to_tensor,
        graph=g,
        type=nnef_op_type,
        inputs=inputs,
        outputs=tuple(output_tensors),
        attribs=attrs or {},
        force_consistent_inputs_shapes=force_consistent_inputs_shapes,
    )
    return output_tensors


def weight_bias_and_output_tensor(
    g,
    node,
    weight_node,
    bias_node,
    name_to_tensor,
    null_ref,
    suffix_weight_name="",
    suffix_bias_name="",
    suffix_out_name="",
):
    if suffix_weight_name == "" and (
        weight_node.data is not None
        and not weight_node.export_name.endswith("__weight")
    ):
        suffix_weight_name = "weight"

    weight_ref = get_or_add_tensor_variable_in_nnef(
        node=weight_node,
        g=g,
        name_to_tensor=name_to_tensor,
        name_suffix=suffix_weight_name,
    )

    bias_ref = null_ref
    if isinstance(bias_node, TensorVariable) and bias_node.shape:
        if suffix_bias_name == "":
            suffix_bias_name = "bias" if bias_node.data is not None else ""
        bias_ref = get_or_add_tensor_variable_in_nnef(
            node=bias_node,
            g=g,
            name_to_tensor=name_to_tensor,
            name_suffix=suffix_bias_name,
        )

    out_node = node.outputs[0]
    out_tensor_name = out_node.export_name
    if suffix_out_name:
        out_tensor_name += suffix_out_name
    output_tensor = NTensor(
        graph=g,
        name=out_tensor_name,
        dtype=weight_ref.dtype,
        shape=tuple(out_node.shape) if out_node.shape else None,
    )
    name_to_tensor[out_tensor_name] = output_tensor
    return weight_ref, bias_ref, output_tensor


def get_list_of_int(
    data_node,
    torch_graph,
    name_to_tensor,
    accept_none: int = 0,
    has_dynamic_axes: bool = True,
    force_none_as_tensor_ref: bool = False,
):
    assert accept_none >= 0
    accepted_none = 0

    def cast_element(node, accepted_none):
        if isinstance(node, PythonConstant):
            # Static size queries may already have been used as tensor
            # operands. Their scalar tensors are inlined by the writer and
            # have no graph assignment, so keep shape attributes literal.
            return int(node.data)
        tensor = name_to_tensor.get(node.export_name)
        if tensor is not None and (
            force_none_as_tensor_ref or has_dynamic_axes
        ):
            return nnef.Identifier(tensor.name)
        val = node.data
        if val is None and accept_none > 0 and accepted_none < accept_none:
            accepted_none += 1
            return val
        return int(val)

    if isinstance(data_node, PythonConstant):
        int_list = [int(_) for _ in data_node.data]
    elif isinstance(data_node, FixedTensorList):
        int_list = [cast_element(_, accepted_none) for _ in data_node.data]
        if any(_ is None for _ in int_list):
            for ax_data in data_node.data:
                if ax_data.data is None:
                    producer = torch_graph.find_data_node_producer(ax_data)
                    producer.realise_output_type_and_size()
                    if ax_data.data is not None:
                        ax_data.data.set_data(ax_data.data.tolist())
            int_list = [cast_element(_, accepted_none) for _ in data_node.data]
            if len([_ for _ in int_list if _ is None]) > 1:
                raise T2NErrorNotImplemented(
                    f"too much unknown dimensions for view {int_list}"
                )
    else:
        raise T2NErrorNotImplemented("Extracting int list from ", data_node)

    assert all(isinstance(_, (nnef.Identifier, int)) for _ in int_list), (
        int_list
    )
    return int_list


def add_cast_nnef_tensor(
    g,
    name_to_tensor,
    nnef_tensor: NTensor,
    cast_to: np.dtype,
    force_full_output_tensor_name: T.Optional[str] = None,
) -> NTensor:
    """Emit a tract dtype cast preserving the input tensor shape."""
    cast_to = np.dtype(cast_to).type
    to_str = numpy_dtype_to_tract_str(cast_to)
    out_name = (
        force_full_output_tensor_name or f"{nnef_tensor.name}_as_{to_str}"
    )
    existing = name_to_tensor.get(out_name)
    if existing is not None:
        if existing.dtype == cast_to and tuple(existing.shape) == tuple(
            nnef_tensor.shape
        ):
            return existing
        raise T2NErrorConsistency(
            f"cast output name collision for {out_name!r}: "
            f"existing dtype/shape {existing.dtype}/{existing.shape}, "
            f"requested {cast_to}/{nnef_tensor.shape}"
        )
    out = NTensor(
        g,
        out_name,
        dtype=cast_to,
        shape=tuple(nnef_tensor.shape),
    )
    name_to_tensor[out_name] = out
    NOperation(
        g,
        type="tract_core_cast",
        inputs=nnef_tensor,
        outputs=out,
        attribs={"to": to_str},
    )
    return out


def cast_to_if_not_dtype_and_variable(
    g,
    name_to_tensor,
    node,
    nnef_tensor: NTensor,
    cast_to: np.dtype,
    suffix: str = "",
):
    """Force casting not expressed in IR graph in case of div for example.

    This is neccessary since tract and maybe other inference engine may not cast
    implicitly to float during div operation for example leading to rounding
    issues.

    """
    if torch_version() < "1.13.0" and cast_to == np.uint64:
        logging.warning(
            "discarded force casting to dtype=%s "
            "since obverved bug prior 1.13.0",
            cast_to,
        )
        cast_to = nnef_tensor.dtype
    # The cast output stands in for ``node``'s output (e.g. the final
    # forced-cast of a div result), so it must be named after
    # ``node.outputs[0]`` (as the previous ``add_single_output_op`` path
    # did). Naming it after the *input* tensor would leave the graph
    # output name (e.g. ``output_0``) unbound.
    out_name = node.outputs[0].export_name
    if suffix:
        out_name += f"_{suffix}"
    out = add_cast_nnef_tensor(
        g,
        name_to_tensor,
        nnef_tensor,
        cast_to=cast_to,
        force_full_output_tensor_name=out_name,
    )
    return out, ["tract_core"]


def _guess_out_dtype_and_shape_tc_shape_of(input_nodes, attrs):
    return torch.int64, (len(input_nodes[0].shape),)


def _guess_out_dtype_and_shape_slice(input_nodes, attrs):
    if len(attrs["begin"]) != 1:
        raise T2NErrorNotImplemented("len(begin) != 1 in slicing")
    if (
        isinstance(attrs["begin"][0], int)
        and isinstance(attrs["end"][0], int)
        and attrs.get("stride", [1])[0] == 1
    ):
        size = attrs["end"][0] - attrs["begin"][0]
        sh = list(input_nodes[0].shape)
        sh[0] = size
        return input_nodes[0].dtype, sh
    raise T2NErrorNotImplemented("complex slicing")


def _guess_out_dtype_and_shape_squeeze(input_nodes, attrs):
    sh = []
    for dim_idx, dim_value in enumerate(input_nodes[0].shape):
        if dim_idx in attrs["axes"]:
            continue
        sh.append(dim_value)
    return input_nodes[0].dtype, tuple(sh)


def _guess_out_dtype_and_shape_transpose(input_nodes, attrs):
    sh = list(input_nodes[0].shape)
    sh = [sh[ax] for ax in attrs["axes"]]
    return (input_nodes[0].dtype, sh)


def _guess_out_dtype_and_shape_unsqueeze(input_nodes, attrs):
    sh = list(input_nodes[0].shape)
    for ax in sorted(attrs["axes"]):
        sh.insert(ax, 1)
    return (input_nodes[0].dtype, sh)


def _guess_out_dtype_and_shape_n_elm_math(input_nodes, attrs):
    # keep biggest volume input
    sh = []
    max_vol = 0
    for inode in input_nodes:
        if (
            isinstance(inode, TensorVariable)
            and inode.shape
            and inode.volume
            and inode.volume > max_vol
        ):
            max_vol = inode.volume
            sh = list(inode.shape)
    return (_promoted_data_nodes_dtype(input_nodes), sh)


def _promoted_data_nodes_dtype(input_nodes):
    """`torch.result_type` of IR data nodes, or the first one's dtype.

    `torch.result_type` takes two operands, and its priority (dimensional
    tensor > 0-dim tensor > Python scalar) must survive the fold, so each
    kind is promoted on its own before they are combined.
    """
    dim_dtype = zero_dim_dtype = None
    scalars = []
    for inode in input_nodes:
        if isinstance(inode, PythonConstant) and _is_python_scalar(inode.data):
            scalars.append(inode.data)
            continue
        dtype = getattr(inode, "dtype", None)
        if (
            dtype is None
            or inode.shape is None
            or is_quantized_dtype(dtype)
            or dtype not in TORCH_TO_NUMPY_DTYPE
        ):
            return input_nodes[0].dtype
        if len(inode.shape) == 0:
            zero_dim_dtype = (
                dtype
                if zero_dim_dtype is None
                else torch.promote_types(zero_dim_dtype, dtype)
            )
        else:
            dim_dtype = (
                dtype
                if dim_dtype is None
                else torch.promote_types(dim_dtype, dtype)
            )
    representatives = [
        torch.empty(shape, dtype=dtype)
        for shape, dtype in (((0,), dim_dtype), ((), zero_dim_dtype))
        if dtype is not None
    ] + scalars
    if not representatives:
        return input_nodes[0].dtype
    if len(representatives) == 1:
        rep = representatives[0]
        return torch.result_type(rep, rep)
    result = representatives[0]
    for operand in representatives[1:]:
        dtype = torch.result_type(result, operand)
        # keep the rank class of the strongest operand seen so far
        rank_shape = (
            (0,) if isinstance(result, torch.Tensor) and result.dim() else ()
        )
        result = torch.empty(rank_shape, dtype=dtype)
    return result.dtype


def _guess_out_dtype_and_shape_tc_cast(input_nodes, attrs):
    return (
        str_to_torch_dtype(attrs["to"]),
        list(input_nodes[0].shape),
    )


def _guess_out_dtype_and_shape_tc_prod_reduce(input_nodes, attrs):
    return (torch.int64, tuple())


def _guess_out_dtype_and_shape(nnef_op_type: str, input_nodes, attrs):
    """Guess output dtype and shape from input nodes and attrs."""
    return {
        "tract_core_shape_of": _guess_out_dtype_and_shape_tc_shape_of,
        "slice": _guess_out_dtype_and_shape_slice,
        "squeeze": _guess_out_dtype_and_shape_squeeze,
        "tract_core_product_reduce": _guess_out_dtype_and_shape_tc_prod_reduce,
        "tract_core_cast": _guess_out_dtype_and_shape_tc_cast,
        "transopose": _guess_out_dtype_and_shape_transpose,
        "unsqueeze": _guess_out_dtype_and_shape_unsqueeze,
        "min": _guess_out_dtype_and_shape_n_elm_math,
        "max": _guess_out_dtype_and_shape_n_elm_math,
        "sub": _guess_out_dtype_and_shape_n_elm_math,
        "add": _guess_out_dtype_and_shape_n_elm_math,
        "div": _guess_out_dtype_and_shape_n_elm_math,
        "mul": _guess_out_dtype_and_shape_n_elm_math,
    }[nnef_op_type](input_nodes, attrs)


class OpHelper:
    def __init__(self, g, node, name_to_tensor, null_ref, inference_target):
        self.g = g
        self.node = node
        self.name_to_tensor = name_to_tensor
        self.null_ref = null_ref
        self.inference_target = inference_target

    def clone_with_new_node(self, node):
        return self.__class__(
            g=self.g,
            node=node,
            name_to_tensor=self.name_to_tensor,
            null_ref=self.null_ref,
            inference_target=self.inference_target,
        )

    def data_nodes_to_nnef_tensors(self, data_nodes):
        return [
            (
                self.get_or_add_tensor_variable_in_nnef(node=dn)
                if dn and not (isinstance(dn.data, str) and dn.data == "none")
                else self.null_ref
            )
            for dn in data_nodes
        ]

    def get_or_add_tensor_variable_in_nnef(self, node, **kwargs):
        return get_or_add_tensor_variable_in_nnef(
            g=self.g, node=node, name_to_tensor=self.name_to_tensor, **kwargs
        )

    def unary_output_op_without_attr(self, nnef_op_type, node):
        self.add_single_output_op_from_nnef_tensors(
            node,
            nnef_op_type=nnef_op_type,
            inputs=self.data_nodes_to_nnef_tensors(node.inputs),
        )

    def emit_dtype_cast(self, node, tensor, to_tract_dtype, full_name=None):
        """Emit a shape-preserving ``tract_core_cast`` for one operand.

        A dtype cast never changes shape, but ``add_single_output_op`` shapes
        the emitted op's output from ``node.outputs[0]`` (the parent op's
        result). When the cast is an *auxiliary* op (e.g. an implicit
        dtype-promotion inserted for a binary op, or a bool/branch cast for a
        ``select``) whose operand has a lower rank than the parent output, that
        borrowed shape fools the rank aligner (:func:`maybe_align_inputs_ranks`)
        into thinking the operand is already full-rank, so it skips the
        broadcast unsqueeze and the operand mis-broadcasts under tract's
        left-aligned expansion (torch right-aligns). Restore the operand's own
        shape so every emitted cast is faithful regardless of the parent node.

        The output is tagged with the cast target dtype, and an identical
        cast already emitted for the same operand is reused rather than
        redefining its output name.
        """
        if full_name is None:
            full_name = f"{tensor.name}_as_{to_tract_dtype}"
        # unknown strings (e.g. TDim) are emitted as is, untagged
        target_dtype = TRACT_STR_TO_NUMPY_DTYPE.get(to_tract_dtype)
        base_name, idx = full_name, 0
        while (existing := self.name_to_tensor.get(full_name)) is not None:
            producer = existing.producer
            if (
                producer is not None
                and producer.type == "tract_core_cast"
                and producer.inputs
                and producer.inputs[0] is tensor
                and producer.attribs.get("to") == to_tract_dtype
            ):
                return existing
            # another tensor owns that name: never redefine it
            idx += 1
            full_name = f"{base_name}_{idx}"
        out = self.add_single_output_op_from_nnef_tensors(
            node=node,
            nnef_op_type="tract_core_cast",
            inputs=tensor,
            attrs={"to": to_tract_dtype},
            force_full_output_tensor_name=full_name,
        )
        out.shape = tuple(tensor.shape)
        if target_dtype is not None:
            out.dtype = target_dtype
        return out

    def _implicits_input_casting(
        self, node, nnef_op_type, inputs, is_node_result: bool = False
    ):
        """Express PyTorch's implicit input casting explicitly in NNEF.

        PyTorch can combine operands with different dtypes, while downstream
        inference engines may require matching dtypes or apply different
        promotion rules. Emit casts to preserve PyTorch's behavior.

        The target dtype depends on the operation:

        - Arithmetic operations use the traced output dtype.
        - Comparisons and min/max use ``torch.result_type`` to determine the
          operand dtype. Comparisons return bool, so their output dtype cannot
          tell us how to promote their operands.
        - Logical binary operations cast their operands to bool.

        For ``torch.result_type``, preserve the distinction between Python
        scalars, zero-dimensional tensors, and tensors with dimensions. A
        one-element vector is still a dimensional tensor; its element count
        does not make it a scalar.

        For example:

        >>> torch.mul(1, torch.rand(10)).dtype
        torch.float32
        >>> torch.mul(torch.arange(10).to(torch.float64), torch.rand(10)).dtype
        torch.float64
        >>> torch.result_type(
        ...     torch.ones(2, dtype=torch.bfloat16),
        ...     torch.ones(2, dtype=torch.float16),
        ... )
        torch.float32

        These rules apply only to operations in the implicit-casting
        allowlists below. Other operations handle casting in their emitters.
        """
        if (nnef_op_type in OPS_IMPLICIT_CAST_BINARY) and len(inputs) == 2:
            dtype_target = np.bool_
            inputs = list(inputs)
            for idx, inp in enumerate(inputs):
                if inp.dtype != dtype_target:
                    to_str = numpy_dtype_to_tract_str(dtype_target)
                    out = self.emit_dtype_cast(node, inp, to_str)
                    inputs[idx] = out
            return tuple(inputs)

        if (
            nnef_op_type in OPS_IMPLICIT_CAST_CONSISTENT_INPS
            and len(inputs) == 2
            and len({_.dtype for _ in inputs}) > 1
        ):
            # Comparisons have bool outputs, so their operand dtype must
            # come from PyTorch's promotion rules, not the output dtype.
            # Preserve scalar-vs-dimensional tensor and Python scalar rules.
            output_dtype = node.outputs[0].dtype
            if (
                is_node_result
                and nnef_op_type in ("max", "min")
                and output_dtype in TORCH_TO_NUMPY_DTYPE
            ):
                # unlike comparisons, max/min results carry the promoted
                # dtype: the trace already holds torch's answer (only when
                # this op produces the node output, not an auxiliary step)
                dtype_target = TORCH_TO_NUMPY_DTYPE[output_dtype]
            else:
                dtype_target = _promoted_operand_dtype(node, inputs)
            inputs = list(inputs)
            for idx, inp in enumerate(inputs):
                if inp.dtype == dtype_target:
                    continue
                to_str = numpy_dtype_to_tract_str(dtype_target)
                out = self.emit_dtype_cast(node, inp, to_str)
                inputs[idx] = out
        if nnef_op_type not in OPS_IMPLICIT_CAST_BY_OUTPUT_DTYPE:
            return inputs
        # Skip the implicit cast when the output dtype is complex: tract
        # has no native complex datum type; t2n carries complex via a
        # trailing-2 real axis instead, so emitting a `tract_core_cast`
        # to `complexf64` here would crash tract at load time.
        if node.outputs[0].dtype in (torch.complex64, torch.complex128):
            return inputs
        final_dtype = TORCH_TO_NUMPY_DTYPE[node.outputs[0].dtype]
        inputs = list(inputs)
        for idx, inp in enumerate(inputs):
            if inp.dtype != final_dtype:
                # Don't emit a `tract_core_cast` from t2n's view-tagged
                # complex (real `(..., 2)` storage tagged as complex64)
                # to a real dtype: the storage IS already real, only
                # the NNEF dtype tag needs updating. Tract has no
                # complex datum type, so the cast would either crash
                # at load or produce wrong values.
                try:
                    inp_is_complex = np.issubdtype(
                        inp.dtype, np.complexfloating
                    )
                except TypeError:
                    inp_is_complex = False
                if inp_is_complex and np.issubdtype(final_dtype, np.floating):
                    # The storage is already real (view-tagged complex
                    # stores `(..., 2)` floats); only the dtype tag
                    # needs updating. Create a fresh NTensor instead of
                    # mutating `inp` in place -- the input may be
                    # shared with other consumers that still expect the
                    # complex tag.
                    retagged = NTensor(
                        self.g,
                        name=f"{inp.name}_as_{numpy_dtype_to_tract_str(final_dtype)}",
                        dtype=final_dtype,
                        shape=tuple(inp.shape),
                    )
                    NOperation(
                        self.g,
                        type="copy",
                        inputs=inp,
                        outputs=retagged,
                    )
                    # visible to the cast-name collision guard
                    self.name_to_tensor[retagged.name] = retagged
                    inputs[idx] = retagged
                    continue
                to_str = numpy_dtype_to_tract_str(final_dtype)
                out = self.emit_dtype_cast(node, inp, to_str)
                inputs[idx] = out
        return tuple(inputs)

    def add_multi_output_op_from_nnef_tensors(
        self,
        node,
        nnef_op_type: str,
        inputs,
        maybe_cast_align_tract: bool = True,
        **kwargs,
    ):
        if not isinstance(inputs, (list, tuple)):
            inputs = (inputs,)
        if (
            isinstance(self.inference_target, TractNNEF)
            and maybe_cast_align_tract
        ):
            inputs = self._implicits_input_casting(node, nnef_op_type, inputs)
        return add_multi_output_op(
            node=node,
            nnef_op_type=nnef_op_type,
            inputs=inputs,
            g=self.g,
            name_to_tensor=self.name_to_tensor,
            **kwargs,
        )

    def add_single_output_op_from_nnef_tensors(
        self,
        node,
        nnef_op_type: str,
        inputs,
        maybe_cast_align_tract: bool = True,
        **kwargs,
    ):
        if not isinstance(inputs, (list, tuple)):
            inputs = (inputs,)
        if (
            isinstance(self.inference_target, TractNNEF)
            and maybe_cast_align_tract
        ):
            inputs = self._implicits_input_casting(
                node,
                nnef_op_type,
                inputs,
                is_node_result=not kwargs.get("output_tensor_name_suffix")
                and not kwargs.get("force_full_output_tensor_name"),
            )
        return add_single_output_op(
            node=node,
            nnef_op_type=nnef_op_type,
            inputs=inputs,
            g=self.g,
            name_to_tensor=self.name_to_tensor,
            **kwargs,
        )

    def cast_to_if_not_dtype_and_variable(
        self,
        node,
        nnef_tensor: NTensor,
        cast_to: np.dtype,
        suffix: str = "",
    ):
        return cast_to_if_not_dtype_and_variable(
            self.g,
            self.name_to_tensor,
            node,
            nnef_tensor,
            cast_to,
            suffix,
        )

    def add_cast_nnef_tensor(
        self,
        nnef_tensor: NTensor,
        cast_to: np.dtype,
        force_full_output_tensor_name: T.Optional[str] = None,
    ) -> NTensor:
        return add_cast_nnef_tensor(
            self.g,
            self.name_to_tensor,
            nnef_tensor,
            cast_to,
            force_full_output_tensor_name,
        )

    def cast_and_add_nnef_operation(self, **kwargs):
        return cast_and_add_nnef_operation(
            graph=self.g, name_to_tensor=self.name_to_tensor, **kwargs
        )

    def add_intermediate_op(
        self,
        src: "NTensor",
        op_type: str,
        attrs: T.Optional[T.Dict[str, T.Any]],
        new_shape: T.Sequence[int],
        suffix: str,
    ) -> "NTensor":
        """Emit an op whose output is a fresh intermediate NTensor.

        `add_single_output_op` derives its output NNEF tensor from
        `node.outputs[0]`, which for chained-helper emits means every
        intermediate would inherit the *final* op's shape. For multi-
        step decomposition we need to author the intermediate NTensor
        by hand: this helper does that.

        The intermediate inherits `src.dtype` (no dtype-change ops
        like `cast` go through this helper -- use the dedicated cast
        emitter for those).

        Args:
            src: the upstream NNEF tensor feeding this op.
            op_type: NNEF op type to emit.
            attrs: op attributes (or None).
            new_shape: shape of the intermediate output.
            suffix: appended to `src.name` to name the new tensor.

        Returns:
            The newly-created NNEF tensor.
        """
        out = NTensor(
            self.g,
            name=f"{src.name}_{suffix}",
            dtype=src.dtype,
            shape=tuple(new_shape),
        )
        NOperation(
            self.g,
            type=op_type,
            attribs=attrs or {},
            inputs=src,
            outputs=out,
        )
        return out

    def add_single_output_op_from_ir_datas(
        self,
        nnef_op_type: str,
        input_nodes: T.List[Data],
        output_tensor_name_suffix: str = "",
        force_full_output_tensor_name: str = "",
        reuse_if_name_exists: bool = False,
        **kwargs,
    ) -> TorchOp:
        """Use input_nodes Data instead of nnef.Tensor.

        Also nnefe
        """
        dtype, shape = _guess_out_dtype_and_shape(
            nnef_op_type, input_nodes, kwargs.get("attrs", {})
        )
        if force_full_output_tensor_name:
            output_name = force_full_output_tensor_name
        else:
            output_name = self.node.outputs[0].name
            if output_tensor_name_suffix:
                output_name += f"_{output_tensor_name_suffix}"
        new_output_data = TensorVariable(
            name=output_name, data=None, dtype=dtype, shape=shape
        )
        # assert output_name not in self.name_to_tensor, output_name
        new_node = TorchOp(
            kind=nnef_op_type,
            module_path=self.node.module_path,
            inputs=input_nodes,
            outputs=[new_output_data],
            scope=self.node.scope,
            op_ref=None,
            call_name=None,
        )
        if (
            reuse_if_name_exists
            and self.name_to_tensor.get(new_output_data.export_name) is not None
        ):
            return new_node

        kwargs["nnef_op_type"] = nnef_op_type
        assert "inputs" not in kwargs
        kwargs["inputs"] = self.data_nodes_to_nnef_tensors(input_nodes)
        _ = self.add_single_output_op_from_nnef_tensors(node=new_node, **kwargs)
        return new_node


class SimpleOpChainer:
    def __init__(self, op_helper: OpHelper, input_data_nodes):
        self.op_helper = op_helper
        self.input_data_nodes = input_data_nodes

    def clone(self):
        return SimpleOpChainer(
            op_helper=self.op_helper,
            input_data_nodes=self.input_data_nodes[:],
        )

    @property
    def output_name(self):
        return self.input_data_nodes[0].export_name

    def chain(self, nnef_op_type, **kwargs):
        reuse_if_name_exists = (
            kwargs.pop("reuse_if_name_exists")
            if "reuse_if_name_exists" in kwargs
            else False
        )
        new_node = self.op_helper.add_single_output_op_from_ir_datas(
            nnef_op_type,
            input_nodes=self.input_data_nodes,
            reuse_if_name_exists=reuse_if_name_exists,
            **kwargs,
        )
        return SimpleOpChainer(
            self.op_helper.clone_with_new_node(new_node), new_node.outputs
        )

    def add_new_input_node(self, input_node, index=-1):
        assert isinstance(input_node, Data)
        new_data = self.input_data_nodes[:]
        new_data.insert(index, input_node)
        return SimpleOpChainer(self.op_helper, new_data)


def resolve_attr_axis_size(op_helper, input_node, axis: int):
    """Resolve `input_node.shape[axis]` for use in a NNEF op attribute.

    When `inference_target.has_dynamic_axes`, emit (and cache) a
    `tract_core_shape_of -> slice -> squeeze` chain to extract the
    runtime size of `axis` and return an `nnef.Identifier` referencing
    that scalar. Otherwise, return the static `int(input_node.shape[axis])`.

    Use this anywhere a shape-derived value lands in an op attribute
    (e.g. `reshape(shape=[...])`, `tile(repeats=[...])`, `slice(end=...)`)
    so the same emitter works in both static and dyn-axes modes
    without baking the trace-time size into the exported graph.
    """
    if not op_helper.inference_target.has_dynamic_axes or (
        input_node.static_axes is not None
        and axis % input_node.rank in input_node.static_axes
    ):
        return int(input_node.shape[axis])
    get_tract_dyn_axis_size_soc(op_helper, input_node, axis)
    return nnef.Identifier(f"{input_node.export_name}_dim{axis}")


def get_tract_dyn_axis_size_soc(
    op_helper, input_node, axis: int
) -> SimpleOpChainer:
    assert input_node.rank - np.abs(axis) >= 0, (
        f"{input_node.rank} - {np.abs(axis)}"
    )
    index_tensor_name = f"{input_node.export_name}_dim{axis}"
    if (
        input_node.static_axes is not None
        and axis % input_node.rank in input_node.static_axes
    ):
        # Keep capture facts frontend-neutral: emit a scalar constant instead
        # of shape_of/slice/squeeze when this axis is proven invariant.
        constant = TensorVariable(
            f"{index_tensor_name}_constant",
            torch.tensor(input_node.shape[axis], dtype=torch.int64),
            [],
            torch.int64,
        )
        # Some callers reference output_name as an NNEF attribute identifier;
        # materialize the scalar instead of leaving an anonymous inline value.
        return SimpleOpChainer(op_helper, [constant]).chain(
            "tract_core_cast",
            attrs={"to": "tdim"},
            force_full_output_tensor_name=index_tensor_name,
            reuse_if_name_exists=True,
        )
    soc = (
        SimpleOpChainer(
            op_helper=op_helper,
            input_data_nodes=[input_node],
        )
        .chain(
            "tract_core_shape_of",
            force_full_output_tensor_name=f"{input_node.export_name}_shape",
            reuse_if_name_exists=True,
        )
        .chain(
            "slice",
            attrs={
                "axes": [0],
                "begin": [axis],
                "end": [axis + 1],
                "stride": [1],
            },
            output_tensor_name_suffix=f"sliced{axis}",
            reuse_if_name_exists=True,
        )
        .chain(
            "squeeze",
            attrs={
                "axes": [0],
            },
            force_full_output_tensor_name=index_tensor_name,
            reuse_if_name_exists=True,
        )
    )
    return soc
