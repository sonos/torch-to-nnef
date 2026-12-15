import typing as T

from torch_to_nnef.exceptions import T2NErrorInvalidArgument
from torch_to_nnef.remodeler import SubnetSignature
from torch_to_nnef_nemo.axis_registry import (
    AxisSymbolRegistry,
)
from torch_to_nnef_nemo.constants import (
    NEMO_INPUT_SYMBOL_SEPARATOR as _SEP,
)


def _build_discovery_maps(
    signatures: T.List[SubnetSignature],
) -> tuple[
    set[str],
    set[str],
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, set[str]],
]:
    disc_subnets: set[str] = {ss.name for ss in signatures}
    disc_inputs: set[str] = set()
    disc_outputs: dict[str, set[str]] = {}
    disc_input_dyn_syms: dict[str, set[str]] = {}
    subnet_dyn_syms: dict[str, set[str]] = {}
    for ss in signatures:
        for i in ss.inputs:
            disc_inputs.add(f"{ss.name}.{i.name}")
            axes = (ss.symbol_axes or {}).get(i.name, {})
            syms = {str(s).upper() for s in axes.values()}
            disc_input_dyn_syms[f"{ss.name}.{i.name}"] = syms
            subnet_dyn_syms.setdefault(ss.name, set()).update(syms)
        disc_outputs.setdefault(ss.name, set()).update(
            o.name for o in ss.outputs
        )
    return (
        disc_subnets,
        disc_inputs,
        disc_outputs,
        disc_input_dyn_syms,
        subnet_dyn_syms,
    )


def _collect_registry_sets(
    registry: AxisSymbolRegistry,
) -> tuple[set[str], set[str], set[str], set[str]]:
    reg_inputs = set(registry.symbols_per_input.keys())
    reg_binds = set(registry.bind_to_dim.keys())
    reg_collapse = set(registry.input_collapse_dims.keys())
    reg_subnets: set[str] = set()
    for q in reg_inputs | reg_binds | reg_collapse:
        if "." in q:
            reg_subnets.add(q.split(".", 1)[0])
    reg_subnets |= set(registry.renamed_symbols_per_subnet.keys())
    reg_subnets |= set(registry.outputs_keep_per_subnet.keys())
    return reg_inputs, reg_binds, reg_collapse, reg_subnets


def _append_unknowns(
    problems: list[str],
    *,
    reg_subnets: set[str],
    disc_subnets: set[str],
    reg_inputs: set[str],
    reg_binds: set[str],
    reg_collapse: set[str],
    disc_inputs: set[str],
) -> None:
    unknown_subnets = sorted(reg_subnets - disc_subnets)
    if unknown_subnets:
        problems.append("unknown subnets: " + ", ".join(unknown_subnets))
    unknown_inputs = sorted(
        (reg_inputs | reg_binds | reg_collapse) - disc_inputs
    )
    if unknown_inputs:
        problems.append("unknown inputs: " + ", ".join(unknown_inputs))


def _check_outputs_keep(
    problems: list[str],
    *,
    registry: AxisSymbolRegistry,
    disc_outputs: dict[str, set[str]],
) -> None:
    for subnet, keep in registry.outputs_keep_per_subnet.items():
        disc = disc_outputs.get(subnet, set())
        extra = sorted(set(keep) - disc)
        if extra:
            problems.append(
                f"outputs_keep for '{subnet}' has unknown: " + ", ".join(extra)
            )


def _check_bind_refs(
    problems: list[str],
    *,
    registry: AxisSymbolRegistry,
    disc_inputs: set[str],
    disc_input_dyn_syms: dict[str, set[str]],
) -> None:
    for tgt_q, src in registry.bind_to_dim.items():
        subnet, _, _ = tgt_q.rpartition(".")
        if not isinstance(src, str) or "." not in src:
            problems.append(f"bind_to_dim for '{tgt_q}' is invalid: {src!r}")
            continue
        src_q, _, sym = src.rpartition(".")
        src_q = f"{subnet}.{src_q}"
        if src_q not in disc_inputs:
            problems.append(
                f"bind_to_dim references unknown source '{src_q}' for '{tgt_q}'"
            )
        if not sym:
            problems.append(
                f"bind_to_dim for '{tgt_q}' missing terminal symbol in '{src}'"
            )
        if sym:
            known = disc_input_dyn_syms.get(src_q, set())
            if str(sym).upper() not in known:
                problems.append(
                    "bind_to_dim symbol '"
                    + str(sym)
                    + "' not in dynamic axes of '"
                    + src_q
                    + "'"
                )


def _check_output_collapse_dims(
    problems: list[str],
    *,
    registry: AxisSymbolRegistry,
    disc_outputs: dict[str, set[str]],
) -> None:
    for qout, axes in registry.output_collapse_dims.items():
        if "." not in qout:
            problems.append(
                f"output_collapse_dims key '{qout}' must be qualified "
                "(subnet.output_name)"
            )
            continue
        subnet, oname = qout.split(".", 1)
        disc = disc_outputs.get(subnet, set())
        if oname not in disc:
            problems.append(
                f"output_collapse_dims references unknown output '{oname}' "
                f"for subnet '{subnet}'"
            )
        for ax in axes:
            if not isinstance(ax, int) or ax < 0:
                problems.append(
                    f"output_collapse_dims for '{qout}' has invalid axis: {ax}"
                )


def _check_collapse_and_renames(
    problems: list[str],
    *,
    registry: AxisSymbolRegistry,
    disc_input_dyn_syms: dict[str, set[str]],
    subnet_dyn_syms: dict[str, set[str]],
) -> None:
    for q, syms in registry.input_collapse_dims.items():
        known = disc_input_dyn_syms.get(q, set())
        for s in syms:
            if str(s).upper() not in known:
                problems.append(
                    f"collapse_dims for '{q}' contains unknown symbol '{s}'"
                )
    for subnet, mapping in registry.renamed_symbols_per_subnet.items():
        known = subnet_dyn_syms.get(subnet, set())
        for _t, srcs in mapping.items():
            for s in srcs:
                if str(s).upper() not in known:
                    problems.append(
                        "renamed_symbols for '"
                        + subnet
                        + "' has unknown source '"
                        + str(s)
                        + "'"
                    )


def dump_registry_from_signatures(
    signatures: T.List[SubnetSignature],
) -> AxisSymbolRegistry:
    symbols: dict[str, dict[int, str]] = {}
    ranks: dict[str, int] = {}
    outputs_keep_per_subnet: dict[str, list[str]] = {}
    original_shapes: dict[str, list[T.Union[int, str]]] = {}

    for ss in signatures:
        outputs_keep_per_subnet[ss.name] = [o.name for o in ss.outputs]
        axes_map = ss.symbol_axes or {}
        for io in ss.inputs:
            q = f"{ss.name}.{io.name}"
            if io.shape:
                ranks[q] = len(io.shape)
                # Preserve discovered dims (ints/strings) for template dump
                original_shapes[q] = list(io.shape)
            if io.name in axes_map and axes_map[io.name]:
                symbols[q] = {
                    int(ax): str(sym) for ax, sym in axes_map[io.name].items()
                }
            else:
                symbols.setdefault(q, {})

    return AxisSymbolRegistry(
        symbols_per_input=symbols,
        rank_per_input=ranks,
        bind_to_dim={},
        input_collapse_dims={},
        renamed_symbols_per_subnet={},
        outputs_keep_per_subnet=outputs_keep_per_subnet,
        original_shape_per_input=original_shapes,
    )


def _batch_collapse_axes(registry: AxisSymbolRegistry, qname: str):
    """Axes of input `qname` whose collapsed symbol is a ``*__BATCH`` one."""
    collapsed = {str(s) for s in registry.input_collapse_dims.get(qname, [])}
    return sorted(
        axis
        for axis, sym in registry.symbols_per_input.get(qname, {}).items()
        if str(sym) in collapsed and str(sym).upper().endswith(f"{_SEP}BATCH")
    )


def _fed_back_input(qout: str) -> str:
    """Input an output state is fed back to: same name, or ``input_*``.

    The split RNN-T decoder names both ``states_0``; the fused
    ``decoder_joint`` maps ``output_states_1`` back to ``input_states_1``.
    """
    subnet, name = qout.split(".", 1)
    if name.startswith("output_"):
        return f"{subnet}.input_{name[len('output_') :]}"
    return qout


def auto_populate_output_collapse_dims(
    registry: AxisSymbolRegistry,
) -> AxisSymbolRegistry:
    """Auto-add batch ``collapse_dims`` for outputs of batch-collapsed subnets.

    For each subnet where at least one input has a ``collapse_dims`` containing
    a ``*__BATCH`` symbol, add a ``collapse_dims`` entry for every output of
    that subnet (taken from ``outputs_keep_per_subnet``). An output fed back
    to a batch-collapsed input (a recurrent state: the RNN-T decoder
    ``states_0`` -> ``states_0``, or ``decoder_joint`` ``output_states_1`` ->
    ``input_states_1``, shaped ``[L, B, H]``) collapses the same axes as that
    input, so it can be fed back as is; any other output collapses axis 0.
    User-provided entries take precedence and are not overwritten.

    Args:
        registry: Axis symbol registry (possibly loaded from config).

    Returns:
        The same registry instance with ``output_collapse_dims`` updated.
    """
    subnets_with_batch_collapse: set[str] = set()
    for qname, syms in registry.input_collapse_dims.items():
        if "." not in qname:
            continue
        subnet = qname.split(".", 1)[0]
        if any(str(s).upper().endswith(f"{_SEP}BATCH") for s in syms):
            subnets_with_batch_collapse.add(subnet)

    if not subnets_with_batch_collapse:
        return registry

    out_collapse = dict(registry.output_collapse_dims)
    for subnet in subnets_with_batch_collapse:
        output_names = registry.outputs_keep_per_subnet.get(subnet, [])
        for oname in output_names:
            qout = f"{subnet}.{oname}"
            if qout not in out_collapse:
                out_collapse[qout] = (
                    _batch_collapse_axes(registry, qout)
                    or _batch_collapse_axes(registry, _fed_back_input(qout))
                    or [0]
                )
    registry.output_collapse_dims = out_collapse
    return registry


def tie_batch_symbols_in_registry(
    registry: AxisSymbolRegistry,
) -> AxisSymbolRegistry:
    """Alias input-namespaced batch symbols to a unified ``BATCH`` per subnet.

    For each subnet, collects all dynamic symbols that end with
    ``f"{_SEP}BATCH"`` and records a rename mapping so they are presented to
    backends as a single ``BATCH`` symbol. This keeps provider-facing symbols
    namespaced while unifying them for tract-facing assertions and adapters.

    Args:
        registry: Axis symbol registry discovered from signatures.

    Returns:
        The same registry instance with ``renamed_symbols_per_subnet`` updated.
    """
    per_subnet_sources: dict[str, set[str]] = {}
    for qname, axes in registry.symbols_per_input.items():
        if "." not in qname:
            continue
        subnet, _ = qname.split(".", 1)
        if subnet == "joint":  # batch of joint may be disimilar
            continue
        syms = [str(s).upper() for s in axes.values()]
        batch_like = [s for s in syms if s.endswith(f"{_SEP}BATCH")]
        if not batch_like:
            continue
        per_subnet_sources.setdefault(subnet, set()).update(batch_like)

    if not per_subnet_sources:
        return registry

    # Merge into existing mapping if present; otherwise initialize fresh
    renamed = dict(registry.renamed_symbols_per_subnet)
    for subnet, srcs in per_subnet_sources.items():
        if not srcs:
            continue
        mapping = dict(renamed.get(subnet, {}))
        # Do not overwrite user-provided target if already present
        tgt = "BATCH"
        existing = set(mapping.get(tgt, []))
        mapping[tgt] = sorted(existing | {str(s) for s in srcs})
        renamed[subnet] = mapping

    registry.renamed_symbols_per_subnet = renamed
    return registry


def validate_registry_against_signatures(
    signatures: T.List[SubnetSignature], registry: AxisSymbolRegistry
) -> None:
    (
        disc_subnets,
        disc_inputs,
        disc_outputs,
        disc_input_dyn_syms,
        subnet_dyn_syms,
    ) = _build_discovery_maps(signatures)
    reg_inputs, reg_binds, reg_collapse, reg_subnets = _collect_registry_sets(
        registry
    )
    problems: list[str] = []
    _append_unknowns(
        problems,
        reg_subnets=reg_subnets,
        disc_subnets=disc_subnets,
        reg_inputs=reg_inputs,
        reg_binds=reg_binds,
        reg_collapse=reg_collapse,
        disc_inputs=disc_inputs,
    )
    _check_outputs_keep(problems, registry=registry, disc_outputs=disc_outputs)
    _check_output_collapse_dims(
        problems, registry=registry, disc_outputs=disc_outputs
    )
    _check_bind_refs(
        problems,
        registry=registry,
        disc_inputs=disc_inputs,
        disc_input_dyn_syms=disc_input_dyn_syms,
    )
    _check_collapse_and_renames(
        problems,
        registry=registry,
        disc_input_dyn_syms=disc_input_dyn_syms,
        subnet_dyn_syms=subnet_dyn_syms,
    )
    if problems:
        details = "; ".join(problems)
        raise T2NErrorInvalidArgument(
            f"shape-config validation failed: {details}"
        )
