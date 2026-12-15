"""Host-side validation of experimental export shape contracts.

Tract's symbolic assertions are optimizer assumptions, not runtime guards.
Call validate_export_inputs before execution, including static-shape artifacts
with tensor-value constraints.
"""

import json
import operator
import tarfile
from functools import reduce
from pathlib import Path

import numpy as np

from torch_to_nnef.exceptions import T2NErrorInvalidArgument

CONTRACT_FILE = "export_contract.json"


def _evaluate(expr, symbols, inputs=None):
    if isinstance(expr, (int, float, bool)):
        return expr
    if isinstance(expr, str):
        return symbols[expr]
    if expr[0] == "literal":
        return np.asarray(expr[1], dtype=expr[2])
    if expr[0] == "input":
        return inputs[expr[1]]
    operations = {
        "all": lambda x: x.all(),
        "item": lambda x: x.item(),
        "max": lambda x: x.max(),
        "dim": lambda x, axis: int(x.shape[axis]),
        "sub": operator.sub,
        "floordiv": operator.floordiv,
        "add": lambda *xs: sum(xs),
        "mul": lambda *xs: reduce(operator.mul, xs, 1),
        "eq": operator.eq,
        "ne": operator.ne,
        "lt": operator.lt,
        "le": operator.le,
        "gt": operator.gt,
        "ge": operator.ge,
        "and": lambda *xs: all(xs),
        "or": lambda *xs: any(xs),
        "not": operator.not_,
        # Python and SymPy Mod both follow the divisor's sign.
        "mod": operator.mod,
        "maximum": max,
        "minimum": min,
    }
    return operations[expr[0]](
        *(_evaluate(x, symbols, inputs) for x in expr[1:])
    )


def validate_export_inputs(artifact, inputs):
    """Validate flattened named/positional tensors against the saved contract.

    This checks shapes, dtypes and serialized scalar/reduction constraints
    without executing the model. Tensor-value checks may read input data.
    It accepts PyTorch tensors or NumPy arrays and returns the resolved shape
    symbols.
    Raises T2NErrorInvalidArgument for a missing/invalid contract or bad inputs.
    Does not extract archive files or evaluate Python/SymPy strings.
    """
    path = Path(artifact)
    try:
        if path.is_dir():
            contract = json.loads((path / CONTRACT_FILE).read_text())
        else:
            contract = _read_archived_contract(path)
        if contract["version"] not in (1, 2):
            raise ValueError("unknown shape contract version")
        specs = contract["inputs"]
        if not isinstance(inputs, dict):
            inputs = dict(zip([x["name"] for x in specs], inputs, strict=True))
        if set(inputs) != {x["name"] for x in specs}:
            raise ValueError("input names do not match the export contract")
        symbols = {}
        for spec in specs:
            _validate_tensor(inputs[spec["name"]], spec, symbols)
        for condition in contract["constraints"]:
            if not _evaluate(condition, symbols):
                raise ValueError(
                    f"shape constraint failed: {condition}; values={symbols}"
                )
        if contract["version"] == 2:
            for condition in contract["data_constraints"]:
                if not _evaluate(condition, symbols, inputs):
                    raise ValueError(f"data constraint failed: {condition}")
        return symbols
    except (OSError, KeyError, ValueError, TypeError, tarfile.TarError) as exc:
        raise T2NErrorInvalidArgument(
            f"Invalid export inputs/contract: {exc}"
        ) from exc


def _read_archived_contract(path):
    # Stream members and stop at the contract. Exports write it first, so
    # weights stored after it are never decompressed; older archives still
    # work, at the cost of a scan.
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            if member.name.removeprefix("./") != CONTRACT_FILE:
                continue
            if not member.isfile():
                raise ValueError("shape contract is not a regular file")
            if member.size > 4 * 1024 * 1024:
                raise ValueError("shape contract exceeds 4 MiB")
            return json.load(archive.extractfile(member))
    raise KeyError(f"{CONTRACT_FILE} not found in archive")


def _validate_tensor(tensor, spec, symbols):
    if not hasattr(tensor, "shape") or not hasattr(tensor, "dtype"):
        raise TypeError(
            f"{spec['name']}: expected a tensor or array, "
            f"got {type(tensor).__name__}"
        )
    shape = tuple(tensor.shape)
    if str(tensor.dtype).removeprefix("torch.") != spec["dtype"]:
        raise ValueError(f"{spec['name']}: expected dtype {spec['dtype']}")
    if len(shape) != len(spec["shape"]):
        raise ValueError(f"{spec['name']}: wrong rank")
    for axis, (size, dim) in enumerate(zip(shape, spec["shape"], strict=True)):
        size = int(size)
        if isinstance(dim, int):
            if size != dim:
                raise ValueError(
                    f"{spec['name']}[{axis}]: expected {dim}, got {size}"
                )
        else:
            quotient, remainder = divmod(size - dim["offset"], dim["scale"])
            if remainder:
                raise ValueError(
                    f"{spec['name']}[{axis}]: violates derived dimension"
                )
            symbol = dim["symbol"]
            if symbols.setdefault(symbol, quotient) != quotient:
                raise ValueError(
                    f"inconsistent values for shared symbol {symbol}"
                )
