import math

import numpy as np
import torch
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.dtypes import (
    HALF_PRECISION_DTYPES,
    SCALAR_TYPE_TO_PYTORCH_TYPE,
    TORCH_DTYPE_TO_TRACT_STR,
)
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.helper import (
    AtenOpRegistry,
    add_single_output_op,
    add_tensor_variable_node_as_nnef_tensor,
    cast_and_add_nnef_operation,
    cast_to_if_not_dtype_and_variable,
    get_or_add_tensor_variable_in_nnef,
    pick_axis,
    resolve_attr_axis_size,
    weight_bias_and_output_tensor,
)
from torch_to_nnef.tensor.quant import QTensorTract
from torch_to_nnef.torch_graph.ir_data import PythonConstant, TensorVariable
from torch_to_nnef.torch_graph.torch_const import (
    ATEN_FROBENIUS_NORM,
    ATEN_LINALG_MATRIX_NORM,
    ATEN_LINALG_NORM,
    ATEN_NORM,
)

OP_REGISTRY = AtenOpRegistry()


def _downcast_dtype_str(node, input_node) -> str:
    """Tract dtype a norm computed in f32 casts back to."""
    return TORCH_DTYPE_TO_TRACT_STR[node.outputs[0].dtype or input_node.dtype]


@OP_REGISTRY.register()
def batch_norm(g, node, name_to_tensor, null_ref, inference_target, **kwargs):
    """Translate operator `aten::batch_norm` to NNEF.

    Nnef inputs:.
        input: tensor<scalar>
        mean: tensor<scalar>
        variance: tensor<scalar>
        offset: tensor<scalar>
        scale: tensor<scalar>
        epsilon: scalar

    nnef op:
        output = offset + scale * (input - mean) / sqrt(variance + epsilon);
    """
    (
        input_node,
        weight_node,
        bias_node,
        running_mean_node,
        running_var_node,
        _,  # training
        _,  # momentum
        eps_node,
        _,  # cudnn_enabled
    ) = node.inputs

    # expand in stored variables export to avoid unsqueeze guessing in graph {
    if isinstance(inference_target, TractNNEF):
        params_nodes = [weight_node, running_mean_node, running_var_node]
        if bias_node.data is not None:
            params_nodes.append(bias_node)
        for param_node in params_nodes:
            if isinstance(param_node.data, QTensorTract):
                raise T2NErrorNotImplemented(
                    "should write unsqueeze within NNEF graph"
                )
            param_node.set_data(param_node.data.unsqueeze(0), force_shape=True)
            for _ in range(input_node.rank - param_node.rank):
                param_node.set_data(
                    param_node.data.unsqueeze(-1), force_shape=True
                )
    # }

    upcast_f32 = (
        isinstance(inference_target, TractNNEF)
        and input_node.dtype in HALF_PRECISION_DTYPES
        and inference_target.force_norm_in_f32
    )
    if upcast_f32:
        running_mean_node.set_data(
            running_mean_node.data.float(), force_dtype=True
        )
        running_var_node.set_data(
            running_var_node.data.float(), force_dtype=True
        )
        # output_tensor.dtype is based on weight_node
    weight_ref, bias_ref, output_ref = weight_bias_and_output_tensor(
        g,
        node,
        weight_node,
        bias_node,
        name_to_tensor,
        null_ref,
        suffix_out_name="_f32" if upcast_f32 else "",
    )
    running_mean_ref = add_tensor_variable_node_as_nnef_tensor(
        name_suffix="running_mean",
        node=running_mean_node,
        g=g,
        name_to_tensor=name_to_tensor,
    )
    running_var_ref = add_tensor_variable_node_as_nnef_tensor(
        name_suffix="running_var",
        node=running_var_node,
        g=g,
        name_to_tensor=name_to_tensor,
    )

    base_inp_ref = get_or_add_tensor_variable_in_nnef(
        g, input_node, name_to_tensor
    )
    custom_fragments = []
    if upcast_f32:
        inp_ref = add_single_output_op(
            g,
            node,
            name_to_tensor,
            "tract_core_cast",
            inputs=base_inp_ref,
            attrs={"to": "f32"},
            output_tensor_name_suffix="_ucast_f32",
        )
        custom_fragments.append("tract_core")
    else:
        inp_ref = base_inp_ref
    cast_and_add_nnef_operation(
        name_to_tensor=name_to_tensor,
        graph=g,
        type="batch_normalization",
        name=f"{node.outputs[0].export_name}_op",
        inputs=(
            inp_ref,
            running_mean_ref,
            running_var_ref,
            bias_ref,
            weight_ref,
        ),
        outputs=output_ref,
        attribs={"epsilon": eps_node.data},
    )
    if upcast_f32:
        inp_ref = add_single_output_op(
            g,
            node,
            name_to_tensor,
            "tract_core_cast",
            inputs=output_ref,
            attrs={"to": TORCH_DTYPE_TO_TRACT_STR[node.outputs[0].dtype]},
        )
    return custom_fragments


@OP_REGISTRY.register()
def instance_norm(node, op_helper, **kwargs):
    """Map PyTorch: 'aten:instance_norm' to NNEF via a fragment.

    `instance_norm(input, weight?, bias?, running_mean?, running_var?,
    use_input_stats, momentum, eps, cudnn_enabled)` normalises each
    `(n, c)` plane independently using `(x - mean) / sqrt(var + eps)`
    over the spatial axes. The optional affine pair is reshaped to
    `(1, C, 1, ..., 1)` and applied as a post-multiply / add. The
    fragment lives in `op/fragment/instance_norm.nnef` and uses only
    NNEF stdlib (`moments` / `sub` / `add` / `sqrt` / `div`).
    """
    input_node = node.inputs[0]
    weight_node = node.inputs[1]
    bias_node = node.inputs[2]
    eps_node = node.inputs[7]
    eps_val = float(eps_node.data) if eps_node.data is not None else 1e-5

    rank = input_node.rank
    if rank < 3:
        raise T2NErrorNotImplemented(
            f"instance_norm needs rank>=3 (N, C, *spatial); got rank {rank}"
        )
    spatial_axes = list(range(2, rank))
    inp_ref = op_helper.get_or_add_tensor_variable_in_nnef(input_node)

    # `aten::instance_norm` passes `None` for absent weight/bias as
    # `prim::Constant[NoneType]`, which becomes a t2n `PythonConstant`.
    # When the user supplies real tensors (whether graph-inputs or
    # baked weights) they show up as `TensorVariable`, so the
    # presence test is "not a PythonConstant", not `data is not None`.
    def _is_real_tensor(p_node):
        return not (isinstance(p_node, PythonConstant) and p_node.data is None)

    has_weight = _is_real_tensor(weight_node)
    has_bias = _is_real_tensor(bias_node)
    affine = has_weight or has_bias

    norm_out = op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "instance_norm",
        inputs=inp_ref,
        attrs={"axes": spatial_axes, "eps": eps_val},
        force_consistent_inputs_shapes=False,
        output_tensor_name_suffix=("in_normed" if affine else ""),
    )

    if not affine:
        return ["instance_norm"]

    # Reshape affine params from `(C,)` to `(1, C, 1, ..., 1)` so they
    # multiply / add along the channel axis without further plumbing.
    # Done with a NNEF `reshape` op (not in-place IR mutation) because
    # weight/bias may be graph inputs with `.data is None`.
    affine_shape = [1, -1] + [1] * (rank - 2)

    def _reshape_affine_param(p_node, suffix):
        p_ref = op_helper.get_or_add_tensor_variable_in_nnef(p_node)
        return op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "reshape",
            inputs=p_ref,
            attrs={"shape": affine_shape},
            output_tensor_name_suffix=suffix,
        )

    cur = norm_out
    if has_weight:
        weight_ref = _reshape_affine_param(weight_node, "in_w_reshape")
        cur = op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "mul",
            inputs=[cur, weight_ref],
            output_tensor_name_suffix=("in_scaled" if has_bias else ""),
        )
    if has_bias:
        bias_ref = _reshape_affine_param(bias_node, "in_b_reshape")
        op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "add",
            inputs=[cur, bias_ref],
        )
    return ["instance_norm"]


def _norm_parse_args(node):
    """Read scalar, dimension, dtype, and linalg norm overloads."""
    args = node.inputs
    source = args[0]
    dtype_node = None
    if node.kind == ATEN_FROBENIUS_NORM:
        _, dims, keep = args
        order, dims, keepdim = 2, dims.data, keep.data
    elif node.kind == ATEN_NORM and len(args) in (2, 3):
        order, dims, keepdim = args[1].data, None, False
        dtype_node = args[2] if len(args) == 3 else None
    else:
        _, order_node, dims_node, keep_node, *tail = args
        order, dims, keepdim = order_node.data, dims_node.data, keep_node.data
        dtype_node = tail[0] if tail else None
    if node.kind in (ATEN_LINALG_NORM, ATEN_LINALG_MATRIX_NORM):
        matrix = node.kind == ATEN_LINALG_MATRIX_NORM or (
            (dims is None and source.rank == 2)
            or (dims is not None and len(dims) == 2)
        )
        if matrix and order not in (None, "fro"):
            raise T2NErrorNotImplemented(
                f"matrix norm with ord={order!r} is not supported "
                "(only Frobenius)"
            )
    if order in (None, "fro"):
        order = 2
    if not isinstance(order, (int, float)):
        raise T2NErrorNotImplemented(f"norm order={order!r}")
    axes = (
        list(range(source.rank))
        if not dims or source.rank == 0
        else [pick_axis(source, dim) for dim in dims]
    )
    dtype = source.dtype
    if dtype_node is not None and dtype_node.data is not None:
        dtype = dtype_node.data
        if isinstance(dtype, int):
            dtype = SCALAR_TYPE_TO_PYTORCH_TYPE[dtype]
    return source, float(order), axes, keepdim, dtype


@OP_REGISTRY.register(
    [
        "norm",
        "linalg_vector_norm",
        "linalg_norm",
        "linalg_matrix_norm",
        "frobenius_norm",
    ]
)
def norm(g, node, name_to_tensor, inference_target, **kwargs):
    """Normalize vector/Frobenius norm schemas, axes, and computation dtype."""
    input_node, order, axes, keepdim, dtype = _norm_parse_args(node)
    input_tensor = get_or_add_tensor_variable_in_nnef(
        g, input_node, name_to_tensor
    )
    if input_node.dtype.is_complex:
        raise T2NErrorNotImplemented("complex norm is not supported")
    custom_fragments = []
    upcast_f32 = (
        order != 1
        and isinstance(inference_target, TractNNEF)
        and inference_target.force_norm_in_f32
        and dtype in HALF_PRECISION_DTYPES
    )
    compute_dtype = torch.float32 if upcast_f32 else dtype
    if compute_dtype != input_node.dtype:
        if not isinstance(inference_target, TractNNEF):
            raise T2NErrorNotImplemented("norm dtype conversion requires Tract")
        input_tensor = add_single_output_op(
            g,
            node,
            name_to_tensor,
            "tract_core_cast",
            inputs=input_tensor,
            attrs={"to": TORCH_DTYPE_TO_TRACT_STR[compute_dtype]},
            output_tensor_name_suffix="norm_cast",
        )
        custom_fragments.append("tract_core")
    attrs = {"axes": axes}
    if order in (0, 1, 2):
        fragment = f"norm_p{int(order)}"
    elif order == math.inf:
        fragment = "norm_pinf"
    elif order == -math.inf:
        fragment = "norm_neg_inf"
    else:
        fragment = "norm_pn"
        attrs["ord"] = order
    out = add_single_output_op(
        g,
        node,
        name_to_tensor,
        fragment,
        inputs=input_tensor,
        attrs=attrs,
        output_tensor_name_suffix="norm" if (not keepdim or upcast_f32) else "",
    )
    if upcast_f32:
        out = add_single_output_op(
            g,
            node,
            name_to_tensor,
            "tract_core_cast",
            inputs=out,
            attrs={"to": TORCH_DTYPE_TO_TRACT_STR[dtype]},
            output_tensor_name_suffix=(
                f"_downcast_{TORCH_DTYPE_TO_TRACT_STR[dtype]}"
                if not keepdim
                else ""
            ),
        )
    if not keepdim:
        add_single_output_op(
            g,
            node,
            name_to_tensor,
            "squeeze",
            inputs=out,
            attrs={"axes": axes},
            pass_quantization_params=True,
        )
    return [fragment] + custom_fragments


@OP_REGISTRY.register(["layer_norm", "native_layer_norm"])
def layer_norm(g, node, name_to_tensor, null_ref, inference_target, **kwargs):
    """Map PyTorch: 'aten:layer_norm', 'aten:native_layer_norm' to NNEF.

    When the input is fp16 and ``inference_target.force_norm_in_f32`` is
    set, sandwich the fragment between an upcast to f32 and a downcast
    back to the traced output dtype: keeps the variance/rsqrt and the
    affine ``(x - mean) * weight + bias`` in f32 for stability, and
    aligns dtypes when an f32-attention residual flows in (which would
    otherwise hit tract's RmsNorm-folded layer_norm op with mismatched
    operand dtypes -- the "tensor is F32, accessed as F16" crash).
    """
    (
        input_tensor_node,
        normalized_shape_node,
        weight_node,
        bias_node,
        eps_node,
        _,  # cudnn_enable selects a backend, not whether affine applies
    ) = node.inputs

    mean_axes = sorted(
        input_tensor_node.rank - r - 1
        for r, _ in enumerate(normalized_shape_node.data)
    )

    # `None` weight/bias arrive as a PythonConstant holding None. A weight or
    # bias fed as a graph input is a TensorVariable whose data is unknown at
    # export time: it is real and must be applied. `LayerNorm(...,
    # elementwise_affine=False)` leaves both at None; `LayerNorm(...,
    # bias=False)` only the bias: fill the missing side with its identity so
    # the trained weight is still applied.
    def _is_missing(p_node):
        return isinstance(p_node, PythonConstant) and p_node.data is None

    weight_missing = _is_missing(weight_node)
    bias_missing = _is_missing(bias_node)
    if weight_missing != bias_missing:
        present = bias_node if weight_missing else weight_node
        fill = torch.ones if weight_missing else torch.zeros
        # Rank 0 so it broadcasts over a dynamic normalized axis; rank
        # alignment emits it as `unsqueeze(0.0, ...)`, which Khronos NNEF
        # accepts (an array literal like `[0.0]` is rejected).
        identity_shape = []
        identity = TensorVariable(
            name=f"{node.outputs[0].export_name}_"
            + ("weight" if weight_missing else "bias"),
            data=fill(identity_shape, dtype=present.dtype),
            shape=identity_shape,
            dtype=present.dtype,
        )
        if weight_missing:
            weight_node = identity
        else:
            bias_node = identity
    # Skip the affine op only when it is provably the identity.
    has_affine = not (weight_missing and bias_missing) and not (
        weight_node.data is not None
        and bias_node.data is not None
        and (bias_node.data == 0).all().tolist()
        and (weight_node.data == 1).all().tolist()
    )

    upcast_f32 = (
        isinstance(inference_target, TractNNEF)
        and input_tensor_node.dtype in HALF_PRECISION_DTYPES
        and inference_target.force_norm_in_f32
    )

    custom_fragments = []

    if upcast_f32 and has_affine:
        # Emit known weight/bias as f32 so the fragment's affine
        # multiply/add stays in the same dtype as the upcast input. Ones
        # fed as graph inputs or computed in the graph are cast below.
        for p_node in (weight_node, bias_node):
            if p_node.data is not None:
                p_node.set_data(p_node.data.float(), force_dtype=True)

    base_inp_ref = get_or_add_tensor_variable_in_nnef(
        g, input_tensor_node, name_to_tensor
    )
    if upcast_f32:
        inp_ref = add_single_output_op(
            g,
            node,
            name_to_tensor,
            nnef_op_type="tract_core_cast",
            inputs=base_inp_ref,
            attrs={"to": "f32"},
            output_tensor_name_suffix="ucast_f32",
        )
        custom_fragments.append("tract_core")
    else:
        inp_ref = base_inp_ref

    op_name = "layer_norm"
    extra_refs = []
    if has_affine:
        op_name = "layer_norm_with_affine"
        for p_node, label in ((weight_node, "weight"), (bias_node, "bias")):
            p_ref = get_or_add_tensor_variable_in_nnef(
                g, p_node, name_to_tensor
            )
            if upcast_f32 and p_node.data is None:
                p_ref, _ = cast_to_if_not_dtype_and_variable(
                    g,
                    name_to_tensor,
                    node,
                    p_ref,
                    cast_to=np.float32,
                    suffix=f"{label}_f32",
                )
            extra_refs.append(p_ref)

    native = (
        isinstance(inference_target, TractNNEF)
        and inference_target.version >= "0.23.10"
        and len(mean_axes) == 1
        and input_tensor_node.dtype
        in (torch.float32, torch.float16, torch.bfloat16)
        and all(len(ref.shape) == 1 for ref in extra_refs)
    )
    attrs = {"mean_axes": mean_axes, "eps": eps_node.data}
    if native:
        op_name = (
            "tract_core_affine_layer_norm"
            if has_affine
            else "tract_core_layer_norm"
        )
        attrs = {"axis": mean_axes[0], "eps": eps_node.data}

    norm_ref = add_single_output_op(
        g,
        node,
        name_to_tensor,
        nnef_op_type=op_name,
        inputs=[inp_ref] + extra_refs,
        attrs=attrs,
        force_consistent_inputs_shapes=not native,
        output_tensor_name_suffix="norm_f32" if upcast_f32 else "",
    )

    if upcast_f32:
        add_single_output_op(
            g,
            node,
            name_to_tensor,
            nnef_op_type="tract_core_cast",
            inputs=norm_ref,
            attrs={"to": TORCH_DTYPE_TO_TRACT_STR[node.outputs[0].dtype]},
        )

    custom_fragments.append("tract_core" if native else op_name)
    return custom_fragments


def prefer_native_tract_rms_norm(inference_target, mean_axes) -> bool:
    """Return True when we should emit tract's native rms_norm primitive.

    Native `tract_transformers_rms_norm` is registered through tract's
    transformers extension, which t2n only auto-enables (via the
    `--nnef-tract-transformers` CLI flag) for tract >= 0.22.0. The native
    op also takes a single integer `axis`, so multi-axis
    `normalized_shape` keeps the fragment fallback.
    """
    return (
        isinstance(inference_target, TractNNEF)
        and inference_target.version >= "0.22.0"
        and len(mean_axes) == 1
    )


@OP_REGISTRY.register(["rms_norm"])
def rms_norm(g, node, name_to_tensor, inference_target, null_ref, **kwargs):
    """Map PyTorch: 'aten:rms_norm' to NNEF.

    Signature from `torch.nn.functional.rms_norm`:
        `rms_norm(input, normalized_shape, weight, eps)`

    Use scaled RMSNorm for compatible single-axis scales from 0.23.7.
    Older targets use RMSNorm followed by multiplication.
    Multi-axis `normalized_shape` and non-tract targets fall back to the
    custom `rms_norm{,_with_affine}` fragments.
    """
    (
        input_tensor_node,
        normalized_shape_node,
        weight_node,
        eps_node,
    ) = node.inputs
    mean_axes = sorted(
        input_tensor_node.rank - r - 1
        for r, _ in enumerate(normalized_shape_node.data)
    )
    eps = 1e-6 if eps_node.data is None else float(eps_node.data)
    weight_defined = weight_node.data is not None
    has_affine = weight_defined and not (weight_node.data == 1).all().tolist()

    if prefer_native_tract_rms_norm(inference_target, mean_axes):
        input_ref = get_or_add_tensor_variable_in_nnef(
            g, input_tensor_node, name_to_tensor
        )
        if (
            has_affine
            and inference_target.version >= "0.23.7"
            and input_tensor_node.dtype == weight_node.dtype
            and input_tensor_node.dtype
            in (torch.float32, torch.float16, torch.bfloat16)
        ):
            weight_ref = get_or_add_tensor_variable_in_nnef(
                g, weight_node, name_to_tensor
            )
            add_single_output_op(
                g,
                node,
                name_to_tensor,
                "tract_core_scaled_rms_norm",
                inputs=[input_ref, weight_ref],
                force_consistent_inputs_shapes=False,
                attrs={"axis": mean_axes[0], "eps": eps},
            )
            return ["tract_core"]
        registry = (
            "tract_core"
            if inference_target.version >= "0.23.0"
            else "tract_transformers"
        )
        rms_ref = add_single_output_op(
            g,
            node,
            name_to_tensor,
            nnef_op_type=f"{registry}_rms_norm",
            inputs=[input_ref],
            attrs={"axis": mean_axes[0], "eps": eps},
            output_tensor_name_suffix="_rms" if has_affine else "",
        )
        if has_affine:
            weight_ref = get_or_add_tensor_variable_in_nnef(
                g, weight_node, name_to_tensor
            )
            add_single_output_op(
                g,
                node,
                name_to_tensor,
                nnef_op_type="mul",
                inputs=[rms_ref, weight_ref],
            )
        return [registry]

    # Fragment fallback: tract < 0.22.0, multi-axis normalized_shape, or
    # non-tract targets (Khronos etc.).
    inputs = [input_tensor_node]
    op_name = "rms_norm"
    if has_affine:
        op_name = "rms_norm_with_affine"
        inputs += [weight_node]
    add_single_output_op(
        g,
        node,
        name_to_tensor,
        nnef_op_type=op_name,
        inputs=[
            get_or_add_tensor_variable_in_nnef(g, _, name_to_tensor)
            for _ in inputs
        ],
        attrs={"mean_axes": mean_axes, "eps": eps},
    )
    return [op_name]


def _native_group_norm(g, node, name_to_tensor):
    input_node, n_groups_node, scale_node, offset_node, eps_node, _ = (
        node.inputs
    )
    inp = get_or_add_tensor_variable_in_nnef(g, input_node, name_to_tensor)
    affine = [
        (op, param)
        for op, param in (("mul", scale_node), ("add", offset_node))
        if not (isinstance(param, PythonConstant) and param.data is None)
    ]
    ref = add_single_output_op(
        g,
        node,
        name_to_tensor,
        "tract_core_group_norm",
        inputs=inp,
        attrs={
            "axis": 1,
            "groups": n_groups_node.data,
            "reduced_axes": list(range(2, input_node.rank)),
            "eps": eps_node.data,
        },
        output_tensor_name_suffix="normalized" if affine else "",
    )
    for i, (op, param) in enumerate(affine):
        value = get_or_add_tensor_variable_in_nnef(g, param, name_to_tensor)
        if input_node.rank > 2:
            value = add_single_output_op(
                g,
                node,
                name_to_tensor,
                "unsqueeze",
                inputs=value,
                attrs={"axes": list(range(1, input_node.rank - 1))},
                output_tensor_name_suffix=f"{op}_channels",
            )
            value.shape = (input_node.shape[1],) + (1,) * (input_node.rank - 2)
        ref = add_single_output_op(
            g,
            node,
            name_to_tensor,
            op,
            inputs=[ref, value],
            output_tensor_name_suffix="scaled" if i + 1 < len(affine) else "",
        )
    return ["tract_core"]


@OP_REGISTRY.register(["group_norm", "native_group_norm"])
def group_norm(
    g, node, name_to_tensor, inference_target, op_helper=None, **kwargs
):
    """Translate operators `aten::group_norm` to NNEF.

    Native GroupNorm reduces the spatial axes and channels per group.
    Apply affine terms separately. The fallback uses this decomposition:

    1. Reshape `input` from `(B, C, *spatial)` to `(B, C, S)` where
       `S = prod(spatial)`. Every reshape only rewrites the axes it changes
       (`axis_start`/`axis_count`), so dynamic batch or spatial axes are
       never baked in, and Tract never has to prove that a volume divided
       by symbolic sizes equals an equivalent product.
    2. Call the `group_norm` fragment, which works entirely in 3D
       `(B, num_groups, C/num_groups * S)` then projects back to
       `(B, C, S)`. The fragment does NOT apply scale/offset.
    3. Reshape the 3D result back to `(B, C, *spatial)`, with spatial sizes
       read from the runtime input shape.
    4. Multiply by `scale` and add `offset`: both pre-unsqueezed to
       trailing-1 shape so NNEF's left-aligned broadcast extends them
       cleanly to the full input rank (this is the same pattern other
       norms use).
    """
    (
        input_node,
        n_groups_node,
        scale_node,
        offset_node,
        eps_node,
        _,  # is_affine_node
    ) = node.inputs
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented(
            "use tract_core_cast in 'group_norm' fragment"
        )

    if (
        inference_target.version >= "0.23.10"
        and input_node.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and not (
            input_node.dtype in HALF_PRECISION_DTYPES
            and inference_target.force_norm_in_f32
        )
    ):
        return _native_group_norm(g, node, name_to_tensor)

    # Pre-unsqueeze scale/offset so NNEF broadcast extends them across
    # the full input rank. After the loop they have shape
    # `(num_channels, 1, 1, ...)` matching `input_node.rank - 1`
    # trailing 1s; NNEF's left-aligned `maybe_align_inputs_ranks` then
    # prepends a single 1 to match the full input rank.
    for nd in [offset_node, scale_node]:
        for _ in range(input_node.rank - nd.rank - 1):
            if isinstance(nd.data, QTensorTract):
                raise T2NErrorNotImplemented(
                    "should write unsqueeze within NNEF graph"
                )
            nd.set_data(nd.data.unsqueeze(-1), force_shape=True)

    upcast_f32 = (
        isinstance(inference_target, TractNNEF)
        and input_node.dtype in HALF_PRECISION_DTYPES
        and inference_target.force_norm_in_f32
    )
    if upcast_f32:
        offset_node.set_data(offset_node.data.float(), force_dtype=True)
        scale_node.set_data(scale_node.data.float(), force_dtype=True)

    offset_ref = add_tensor_variable_node_as_nnef_tensor(
        name_suffix="offset",
        node=offset_node,
        g=g,
        name_to_tensor=name_to_tensor,
    )
    scale_ref = add_tensor_variable_node_as_nnef_tensor(
        name_suffix="scale",
        node=scale_node,
        g=g,
        name_to_tensor=name_to_tensor,
    )

    inp_ref = get_or_add_tensor_variable_in_nnef(g, input_node, name_to_tensor)
    custom_fragments = []
    if upcast_f32:
        inp_ref = add_single_output_op(
            g,
            node,
            name_to_tensor,
            "tract_core_cast",
            inputs=inp_ref,
            attrs={"to": "f32"},
            output_tensor_name_suffix="_ucast_f32",
        )
        custom_fragments.append("tract_core")

    batch_size = input_node.shape[0]
    num_channels = input_node.shape[1]
    flat_spatial = 1
    for d in input_node.shape[2:]:
        flat_spatial *= int(d)
    flat_3d_shape = (batch_size, num_channels, flat_spatial)
    final_shape = tuple(int(d) for d in input_node.shape)
    # A rank-2 input has no spatial axis: (B, C) -> (B, C, 1) -> (B, C).
    if input_node.rank == 2:
        flatten_attrs = {"shape": [0, 0, 1]}
        restore_attrs = {"shape": [0, 0]}
    else:
        flatten_attrs = {
            "shape": [-1],
            "axis_start": 2,
            "axis_count": input_node.rank - 2,
        }
        restore_attrs = {
            "shape": [
                resolve_attr_axis_size(op_helper, input_node, axis)
                if op_helper is not None
                else int(input_node.shape[axis])
                for axis in range(2, input_node.rank)
            ],
            "axis_start": 2,
            "axis_count": 1,
        }
    np_dtype = offset_node.np_dtype if upcast_f32 else input_node.np_dtype

    base = node.outputs[0].export_name

    # Reshape input to 3D `(B, C, S)`.
    input_3d_name = f"{base}_gn_input_3d"
    input_3d_tensor = NTensor(
        g, input_3d_name, dtype=np_dtype, shape=flat_3d_shape
    )
    name_to_tensor[input_3d_name] = input_3d_tensor
    cast_and_add_nnef_operation(
        graph=g,
        name_to_tensor=name_to_tensor,
        type="reshape",
        name=f"{input_3d_name}_op",
        inputs=(inp_ref,),
        outputs=(input_3d_tensor,),
        attribs=flatten_attrs,
    )

    # Call the simplified group_norm fragment in 3D.
    custom_fragments.append("group_norm")
    gn_3d_name = f"{base}_gn_norm_3d"
    gn_3d_tensor = NTensor(g, gn_3d_name, dtype=np_dtype, shape=flat_3d_shape)
    name_to_tensor[gn_3d_name] = gn_3d_tensor
    cast_and_add_nnef_operation(
        graph=g,
        name_to_tensor=name_to_tensor,
        type="group_norm",
        name=f"{gn_3d_name}_op",
        inputs=(input_3d_tensor,),
        outputs=(gn_3d_tensor,),
        attribs={
            "epsilon": eps_node.data,
            "num_groups": n_groups_node.data,
            "num_channels": num_channels,
        },
    )

    # Reshape back to original `(B, C, *spatial)` shape.
    reshaped_name = f"{base}_gn_reshape_back"
    reshaped_tensor = NTensor(
        g, reshaped_name, dtype=np_dtype, shape=final_shape
    )
    name_to_tensor[reshaped_name] = reshaped_tensor
    cast_and_add_nnef_operation(
        graph=g,
        name_to_tensor=name_to_tensor,
        type="reshape",
        name=f"{reshaped_name}_op",
        inputs=(gn_3d_tensor,),
        outputs=(reshaped_tensor,),
        attribs=restore_attrs,
    )

    # Apply scale.
    scaled_name = f"{base}_gn_scaled"
    scaled_tensor = NTensor(g, scaled_name, dtype=np_dtype, shape=final_shape)
    name_to_tensor[scaled_name] = scaled_tensor
    cast_and_add_nnef_operation(
        graph=g,
        name_to_tensor=name_to_tensor,
        type="mul",
        name=f"{scaled_name}_op",
        inputs=(reshaped_tensor, scale_ref),
        outputs=(scaled_tensor,),
        attribs={},
    )

    # Apply offset; `add_single_output_op` wires the last op to
    # `node.outputs[0]` (the model's output).
    out_ref = add_single_output_op(
        g=g,
        name_to_tensor=name_to_tensor,
        node=node,
        nnef_op_type="add",
        inputs=(scaled_tensor, offset_ref),
        output_tensor_name_suffix="_f32" if upcast_f32 else "",
    )
    if upcast_f32:
        add_single_output_op(
            g,
            node,
            name_to_tensor,
            "tract_core_cast",
            inputs=out_ref,
            attrs={"to": _downcast_dtype_str(node, input_node)},
        )
    return custom_fragments


@OP_REGISTRY.register()
def _weight_norm(g, node, name_to_tensor, inference_target, **kwargs):
    """https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/WeightNorm.cpp#L82.

    Formulation:
        v * (g / norm(v, 2, dim=dim_node))

    Note:
        this is a form of unit norm with scale g
    """
    (
        vin_node,
        gin_node,
        dim_node,
    ) = node.inputs

    assert isinstance(dim_node.data, int)

    upcast_f32 = (
        isinstance(inference_target, TractNNEF)
        and vin_node.dtype in HALF_PRECISION_DTYPES
        and inference_target.force_norm_in_f32
    )
    custom_fragments = ["weight_norm"]
    inp_ref = get_or_add_tensor_variable_in_nnef(g, vin_node, name_to_tensor)
    if upcast_f32:
        gin_node.set_data(gin_node.data.float(), force_dtype=True)
        inp_ref = add_single_output_op(
            g,
            node,
            name_to_tensor,
            "tract_core_cast",
            inputs=inp_ref,
            attrs={"to": "f32"},
            output_tensor_name_suffix="upcast_f32",
        )
        custom_fragments.append("tract_core")

    out_ref = add_single_output_op(
        g=g,
        name_to_tensor=name_to_tensor,
        node=node,
        nnef_op_type="weight_norm",
        inputs=(
            inp_ref,
            get_or_add_tensor_variable_in_nnef(g, gin_node, name_to_tensor),
        ),
        attrs={
            "axes": [
                i for i, _ in enumerate(vin_node.shape) if i != dim_node.data
            ],
        },
        output_tensor_name_suffix="_f32" if upcast_f32 else "",
    )
    if upcast_f32:
        add_single_output_op(
            g,
            node,
            name_to_tensor,
            "tract_core_cast",
            inputs=out_ref,
            attrs={"to": _downcast_dtype_str(node, vin_node)},
        )
    return custom_fragments


@OP_REGISTRY.register()
def renorm(node, op_helper, **kwargs):
    """Map PyTorch: `aten::renorm(self, p, dim, maxnorm)`.

    Compute the p-norm of each slice along `dim` (reduce over every
    other axis with keepdim=True), then call the `renorm` fragment
    which builds `scale = min(1, maxnorm / (norm + eps))` and
    multiplies.
    """
    input_node, p_node, dim_node, maxnorm_node = node.inputs
    p = p_node.data
    dim = pick_axis(input_node, dim_node.data)
    maxnorm = float(maxnorm_node.data)

    other_axes = [i for i in range(input_node.rank) if i != dim]
    inp = op_helper.get_or_add_tensor_variable_in_nnef(input_node)

    if p == 2:
        norm_frag = "norm_p2"
        norm_attrs = {"axes": other_axes}
        norm_deps = ["norm_p2"]
    elif p == 1:
        norm_frag = "norm_p1"
        norm_attrs = {"axes": other_axes}
        norm_deps = ["norm_p1"]
    else:
        norm_frag = "norm_pn"
        norm_attrs = {"axes": other_axes, "ord": int(p)}
        norm_deps = ["norm_pn"]

    norm_ref = op_helper.add_single_output_op_from_nnef_tensors(
        node,
        norm_frag,
        inputs=[inp],
        attrs=norm_attrs,
        force_consistent_inputs_shapes=False,
        output_tensor_name_suffix="_renorm_norm",
    )
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "renorm",
        inputs=[inp, norm_ref],
        attrs={"maxnorm": maxnorm},
        force_consistent_inputs_shapes=False,
    )
    return norm_deps + ["renorm"]
