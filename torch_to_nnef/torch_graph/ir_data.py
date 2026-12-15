"""Abstractions used in torch_to_nnef internal graph data IR.

The goal is that these elements are:
- extracted/parsed from PyTorch graph data structs
- translated to NNEF graph data structs

"""

import re
import typing as T
from dataclasses import dataclass

import numpy as np
import torch

from torch_to_nnef.dtypes import (
    TORCH_TO_NUMPY_DTYPE,
    dtype_is_whole_number,
    is_quantized_dtype,
    str_to_torch_dtype,
)
from torch_to_nnef.exceptions import (
    T2NError,
    T2NErrorConsistency,
    T2NErrorIRDataConsistency,
    T2NErrorMisuse,
    T2NErrorNotImplemented,
    T2NErrorTorchNotFoundDataNode,
    T2NErrorTorchUnableToTraceData,
)
from torch_to_nnef.torch_graph.torch_const import (
    ATEN_SCALARIMPLICIT,
    BOOLTYPE_KIND,
    CONSTANT_KIND,
    DICTTYPE_KIND,
    FLOATTYPE_KIND,
    INTTYPE_KIND,
    NUMBERTYPE_KIND,
    TENSORTYPE_KIND,
    TUPLETYPE_KIND,
)
from torch_to_nnef.utils import NamedItem, ReactiveNamedItemDict

UNKNOWN_TRACE_SHAPE_VALUE = 321


def _array_data_equal(left, right) -> bool:
    return (
        isinstance(left, np.ndarray)
        and isinstance(right, np.ndarray)
        and left.shape == right.shape
        and left.dtype == right.dtype
        and bool(np.array_equal(left, right))
    )


def _tensor_data_equal(left, right) -> bool:
    if not isinstance(left, torch.Tensor) or not isinstance(
        right, torch.Tensor
    ):
        return False
    if left.__class__ is not right.__class__:
        return False
    if (
        left.shape != right.shape
        or left.dtype != right.dtype
        or left.layout != right.layout
    ):
        return False
    if left.__class__ is not torch.Tensor:
        return True
    if left.device.type == "meta" or right.device.type == "meta":
        return left.device.type == right.device.type
    return bool(torch.equal(left, right))


def _data_equal(left, right) -> bool:
    if left is right:
        return True
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return _array_data_equal(left, right)
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return _tensor_data_equal(left, right)
    return left == right


def cleanup_data_name(name: str) -> str:
    for sep in ["/", "[", "]", ".", "-"]:
        name = re.sub(r"\s+", "_", name.replace(sep, "_"))
    return name


@dataclass
class Data(NamedItem):
    """Base abstract T2N IR data holder."""

    name: str
    data: T.Any

    def set_data(self, data: T.Any, *args, **kwargs):
        self.data = data

    def __post_init__(self):
        self.debug_name = self.name
        self.name = cleanup_data_name(self.name)

    @property
    def is_container(self) -> bool:
        return False

    @property
    def export_name(self) -> str:
        return cleanup_data_name(self.name)

    @property
    def shaped(self) -> bool:
        return False

    @property
    def typed(self) -> bool:
        return False

    @property
    def shaped_and_typed(self) -> bool:
        return self.shaped and self.typed

    @property
    def tracable(self) -> bool:
        return self.shaped_and_typed

    @property
    def is_constant(self):
        raise T2NErrorNotImplemented()

    def __hash__(self):
        return hash(self.name)


class TensorDataSlot:
    """Prevent uncontrolled assignation of tensor data in Data nodes."""

    def __init__(self):
        self.private = "_data"

    def __get__(self, obj, objtype=None):
        return getattr(obj, self.private, None)

    def __set__(self, obj, value):
        # Allow first assignment only
        if hasattr(obj, self.private):
            raise T2NErrorMisuse(
                f"{obj.name}: direct reassignment of .data is forbidden; "
                f"use set_data(...) instead"
            )
        setattr(obj, self.private, value)


@dataclass
class TensorVariable(Data):
    shape: T.Optional[T.List[int]]
    dtype: T.Optional[torch.dtype]

    # used as reference in case of Op outputs
    data = TensorDataSlot()

    quant: T.Optional[T.Dict[str, T.Any]] = None
    _traced_data: T.Optional[torch.Tensor] = None
    module_attr: bool = False
    # Axes proven constant over the capture contract, not inferred from example
    # sizes. None means no capture metadata; an empty set has no proven axes.
    static_axes: T.Optional[T.FrozenSet[int]] = None

    def set_data(  # pylint: disable=arguments-differ
        self, data, *args, force_shape=False, force_dtype=False, **kwargs
    ):
        if force_shape and self.shape is not None:
            self.shape = list(data.shape)

        if force_dtype and self.dtype is not None:
            self.dtype = data.dtype

        # Explicit mutation path
        self._validate_data(data)
        object.__setattr__(self, "_data", data)

    def _validate_data(self, value):
        if value is None:
            return

        if isinstance(value, torch.Tensor):
            if (
                not (
                    len(value.shape) == 0
                    and len(self.shape) == 1
                    and self.shape[0] == 1
                )
                or len(value.shape) == 1
                and len(self.shape) == 0
                and value.shape[0] == 1
            ) and list(value.shape) != self.shape:
                raise T2NErrorIRDataConsistency(
                    f"{self.name}: shape mismatch {value.shape} != {self.shape}"
                )
            if value.dtype != self.dtype:
                raise T2NErrorIRDataConsistency(
                    f"{self.name}: dtype mismatch {value.dtype} != {self.dtype}"
                )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.data is None:
            return

        if self.dtype is None or self.shape is None:
            raise T2NErrorIRDataConsistency(
                "dtype and shape must be specified when data is provided"
            )

        if self.dtype != self.data.dtype:
            raise T2NErrorIRDataConsistency(
                f"dtype mismatch: declared {self.dtype}, "
                f"but data has dtype {self.data.dtype}"
            )

        # shape validation / inference
        data_shape = list(self.data.shape)
        if self.shape is None:
            self.shape = data_shape
        if list(self.shape) != data_shape:
            raise T2NErrorIRDataConsistency(
                f"shape mismatch: declared {self.shape}, "
                f"but data has shape {data_shape}"
            )

    @property
    def slug(self) -> str:
        return (
            f"{self.export_name}: {self.dtype}@{self.shape}" + ""
            if not self.quant
            else (
                f"q8(scale={self.quant['scale']}, "
                f"zerop={self.quant['zero_point']})"
            )
        )

    def cast_float_inplace(self):
        if self.data is not None:
            self.set_data(self.data.float(), force_dtype=True)

    @property
    def np_dtype(self):
        assert self.dtype is not None
        return TORCH_TO_NUMPY_DTYPE[self.dtype]

    @property
    def rank(self) -> T.Optional[int]:
        if self.data is not None:
            return len(self.data.shape)
        return len(self.shape) if self.shape is not None else None

    @property
    def volume(self) -> T.Optional[int]:
        if self.shape is None:
            return None
        vol = 1
        for s in self.shape:
            vol *= s
        return vol

    @property
    def shaped(self) -> bool:
        return self.shape is not None

    @property
    def typed(self) -> bool:
        return bool(self.dtype)

    @property
    def is_constant(self) -> bool:
        return self.data is not None

    @property
    def needs_trace_values(self) -> bool:
        """Indices and masks must retain values during shape inference."""
        return self.dtype == torch.bool or dtype_is_whole_number(self.dtype)

    @property
    def tracable(self) -> bool:
        if is_quantized_dtype(self.dtype) and self.quant is None:
            return False
        st = self.shaped_and_typed
        # Integer indices and boolean masks determine downstream indexing;
        # shape/dtype placeholders cannot substitute for their real values.
        need_data_realisation = (
            self.needs_trace_values
            and self._traced_data is None
            and self.data is None
        )
        return st and not need_data_realisation

    @property
    def tracing_data(self):
        """Generate data if is not fixed based on tensor information.

        we use it to produce computation trace

        """
        if not self.tracable:
            raise T2NErrorTorchUnableToTraceData(self)

        if self.data is not None:
            return self.data
        if self._traced_data is None:
            if self.needs_trace_values:
                raise T2NErrorConsistency(f"missing index/mask values: {self}")
        else:
            return self._traced_data

        data = torch.empty(
            [
                UNKNOWN_TRACE_SHAPE_VALUE if x is None else x
                for x in (self.shape or [])
            ],
        )
        if is_quantized_dtype(self.dtype):
            return torch.quantize_per_tensor(
                data,
                scale=self.quant["scale"],
                zero_point=self.quant["zero_point"],
                dtype=self.dtype,
            )
        return data.to(self.dtype)

    SCALAR_TYPE_KIND_TO_DTYPE = {
        INTTYPE_KIND: torch.int64,
        FLOATTYPE_KIND: torch.float32,
        BOOLTYPE_KIND: torch.bool,
    }

    @classmethod
    def parse(cls, node_c_value: torch._C.Value) -> "TensorVariable":
        node_type = node_c_value.type()
        scalar_dtype = cls.SCALAR_TYPE_KIND_TO_DTYPE.get(node_type.kind())
        if scalar_dtype is not None:
            # Python-typed scalar SSA value (int, float, bool). Inlined or
            # constfolded JIT graphs surface these for ops like `aten::Int`,
            # `aten::Bool`, `aten::div(int,int) -> float` that survived
            # specialization. Represent as a 1-element tensor of the right
            # dtype, mirroring how INT scalars were already handled.
            dtype = scalar_dtype
            shape = [1]
        elif node_type.kind() == NUMBERTYPE_KIND:
            parent_node = node_c_value.node()
            if parent_node.kind() == ATEN_SCALARIMPLICIT:
                inner_type = parent_node.input().type()
                stype = inner_type.scalarType()
                dtype = str_to_torch_dtype(stype) if stype else None
                shape = inner_type.sizes()
            else:
                # A bare `Scalar`/number SSA value with no `ScalarImplicit`
                # wrapper: e.g. `Tensor.item()` (`aten::item -> Scalar`), or a
                # submodule `forward(seqlen)` parameter typed `Scalar` because
                # it was called with a 0-d tensor (Qwen2.5-VL's vision tower
                # passes `grid_thw.max()` into a rotary embedding -> `arange`).
                # Represent as an int64 scalar; the recursive-input path
                # (`_parse_inputs`) overrides dtype/shape from the concrete
                # traced argument when one is available.
                dtype = torch.int64
                shape = [1]
        else:
            stype = node_type.scalarType()
            dtype = str_to_torch_dtype(stype) if stype else None
            shape = node_type.sizes()
        return cls(
            name=node_c_value.debugName(),
            shape=shape,
            dtype=dtype,
            data=node_c_value.toIValue(),
            quant=None,
        )

    def into_tensor_variable(self):
        return self

    def __eq__(self, other) -> bool:
        # Fast path: identical objects are always equal
        if self is other:
            return True
        # check by name first
        # since faster than isinstance
        try:
            if self.name != other.name or not isinstance(other, TensorVariable):
                return False
        except AttributeError:
            return False
        return (
            self.shape == other.shape
            and self.dtype == other.dtype
            and _data_equal(self.data, other.data)
            and self.quant == other.quant
        )

    def __hash__(self):
        return hash(self.name)


@dataclass
class PythonConstant(Data):
    data: T.Any

    @property
    def is_constant(self) -> bool:
        return True

    @property
    def np_dtype(self) -> np.dtype:
        raise T2NErrorNotImplemented()

    @property
    def shaped(self) -> bool:
        return True

    @property
    def typed(self) -> bool:
        return True

    @property
    def tracable(self) -> bool:
        return True

    @property
    def tracing_data(self):
        return self.data

    def __hash__(self):
        return hash(self.name)

    def cast_float_inplace(self):
        self.data = float(self.data)

    def into_tensor_variable(self):
        data = self.data
        if not isinstance(data, torch.Tensor):
            if self.data == "none":
                raise T2NError("'None' can not be transformed TensorVariable")
            data = torch.tensor(self.data)
        return TensorVariable(
            name=self.name, data=data, shape=list(data.shape), dtype=data.dtype
        )


@dataclass
class BlobTorchScriptObject(Data):
    """Used only in Quantized Operators from our current obervation."""

    @property
    def np_dtype(self) -> np.dtype:
        raise T2NErrorNotImplemented()

    @property
    def tracable(self) -> bool:
        return True

    @property
    def tracing_data(self):
        return self.data

    def __hash__(self):
        return hash(self.name)


@dataclass
class TupleTensors(Data):
    """Used as transition object only.

    None should be remaining once graph is fully expanded

    """

    data: T.List[TensorVariable]

    @property
    def slug(self) -> str:
        slugs = ", ".join(_.slug for _ in self.data)
        return f"tupleTensor({self.export_name})({slugs})"

    @property
    def dtype(self):
        return None

    @property
    def shaped(self) -> bool:
        return all(_.shaped for _ in self.data)

    @property
    def typed(self) -> bool:
        return all(_.typed for _ in self.data)

    @property
    def is_constant(self) -> bool:
        return all(data.is_constant for data in self.data)

    @property
    def is_container(self) -> bool:
        return True

    def iter(self):
        return self.data

    @classmethod
    def parse_from_tuple_type(
        cls, node_c_value: torch._C.Value
    ) -> "TupleTensors":
        node_type = node_c_value.type()
        name = node_c_value.debugName()
        assert node_type.kind() == TUPLETYPE_KIND
        elements = []
        for idx, elm in enumerate(node_type.elements()):
            if elm.kind() == TENSORTYPE_KIND:
                stype = elm.scalarType()
                shape = elm.sizes()
            elif elm.kind() == INTTYPE_KIND:
                stype = "int"
                shape = [1]
            else:
                raise T2NErrorNotImplemented(elm.kind())
            dtype = str_to_torch_dtype(stype) if stype else None
            elm_data = TensorVariable(
                name=f"{name}_{idx}",
                shape=shape,
                dtype=dtype,
                data=None,
            )
            elements.append(elm_data)
        return TupleTensors(name, elements)

    def __hash__(self):
        return hash(self.slug)


TtupleOrVar = T.Union[TensorVariable, TupleTensors]


@dataclass
class FixedTensorList(Data):
    """FixedTensorList is a list that contains tensor constant or not."""

    data: T.Sequence[T.Union[TensorVariable, PythonConstant]]

    @property
    def slug(self) -> str:
        slugs = ", ".join(_.slug for _ in self.data)
        return f"fixedTensorList({self.export_name})({slugs})"

    @property
    def is_constant(self) -> bool:
        return all(data.is_constant for data in self.data)

    @property
    def shaped(self) -> bool:
        return all(_.shaped for _ in self.data)

    @property
    def typed(self) -> bool:
        return all(_.typed for _ in self.data)

    @property
    def tracing_data(self) -> T.List[torch.Tensor]:
        return [d.tracing_data for d in self.data]

    @property
    def is_container(self) -> bool:
        return True

    def iter(self):
        return self.data

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        datas = "".join(f"\t\t\t{d},\n" for d in self.data)
        return f"FixedTensorList(name='{self.name}', data=[\n{datas}\t\t])"


@dataclass
class DictTensors(Data):
    """Used as transition object only.

    None should be remaining once graph is fully expanded

    """

    data: T.Dict[str, TensorVariable]

    @property
    def slug(self) -> str:
        slugs = ", ".join(f"{k}: {n.slug}" for k, n in self.data.items())
        return f"dictTensor({self.export_name})({slugs})"

    @property
    def dtype(self):
        return None

    @property
    def shaped(self) -> bool:
        return all(_.shaped for _ in self.data.values())

    @property
    def typed(self) -> bool:
        return all(_.typed for _ in self.data.values())

    @property
    def is_constant(self) -> bool:
        return all(data.is_constant for data in self.data.values())

    @property
    def is_container(self) -> bool:
        return True

    def iter(self):
        return self.data.values()

    @classmethod
    def parse_from_dic_node_c_value(
        cls, node_c_value: torch._C.Value, data_nodes: ReactiveNamedItemDict
    ) -> "DictTensors":
        node_type = node_c_value.type()
        name = node_c_value.debugName()
        assert node_type.kind() == DICTTYPE_KIND
        elements = {}
        key = None
        for idx, c_val in enumerate(node_c_value.node().inputs()):
            if idx % 2 == 0:
                if (
                    str(c_val.type()) in ["str", "int"]
                    and c_val.node().kind() == CONSTANT_KIND
                ):
                    key = c_val.node()["value"]
                else:
                    raise T2NErrorNotImplemented()
            else:
                assert key is not None
                try:
                    elm_data = data_nodes.get_by_name(
                        cleanup_data_name(c_val.debugName())
                    )
                except T2NErrorTorchNotFoundDataNode:
                    ctype = c_val.type()
                    stype = ctype.scalarType()
                    dtype = str_to_torch_dtype(stype) if stype else None
                    elm_data = TensorVariable(
                        name=c_val.debugName(),
                        shape=ctype.sizes(),
                        dtype=dtype,
                        data=None,
                    )
                elements[key] = elm_data
        return DictTensors(name, elements)

    def __hash__(self):
        return hash(self.slug)
