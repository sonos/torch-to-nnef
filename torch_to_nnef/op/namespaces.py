"""Names shared by PyTorch operator registration, capture and lowering."""

NAMESPACE_SEPARATOR = "::"

ATEN_NAMESPACE = "aten"
PRIM_NAMESPACE = "prim"
QUANTIZED_NAMESPACE = "quantized"
T2N_NAMESPACE = "t2n"
T2N_EXTRA_NAMESPACE = "t2n_extra"
TORCHVISION_NAMESPACE = "torchvision"
T2N_EXPORT_NAMESPACE = "torch_to_nnef_export"
WIRED_CUSTOM_NAMESPACE = "wired_custom"

ATEN_STARTID = ATEN_NAMESPACE + NAMESPACE_SEPARATOR
PRIM_STARTID = PRIM_NAMESPACE + NAMESPACE_SEPARATOR
QUANTIZED_STARTID = QUANTIZED_NAMESPACE + NAMESPACE_SEPARATOR
T2N_STARTID = T2N_NAMESPACE + NAMESPACE_SEPARATOR
T2N_EXTRA_STARTID = T2N_EXTRA_NAMESPACE + NAMESPACE_SEPARATOR
TORCHVISION_STARTID = TORCHVISION_NAMESPACE + NAMESPACE_SEPARATOR
T2N_EXPORT_STARTID = T2N_EXPORT_NAMESPACE + NAMESPACE_SEPARATOR
CUSTOMOP_KIND = WIRED_CUSTOM_NAMESPACE + NAMESPACE_SEPARATOR

# FX formats an overload as namespace.op.overload, unlike a schema name.
T2N_EXPORT_FX_PREFIX = T2N_EXPORT_NAMESPACE + "."


def split_op_kind(kind: str) -> tuple[str, str]:
    """Return the namespace and name, preserving unqualified IR names."""
    namespace, separator, name = kind.partition(NAMESPACE_SEPARATOR)
    return (namespace, name) if separator else ("", kind)
