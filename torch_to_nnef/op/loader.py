"""Discover and import custom operator handlers for export."""

import importlib
import logging
import os
import typing as T
from importlib import metadata as importlib_metadata

import torch

from torch_to_nnef.exceptions import T2NErrorInvalidArgument
from torch_to_nnef.utils import dedup_list, torch_version

LOGGER = logging.getLogger(__name__)


def _gather_extra_modules(
    load_extra_op_modules: T.Optional[T.List[str]],
    discover_extra_entrypoints: bool,
):
    mods: T.List[str] = []
    if load_extra_op_modules:
        mods.extend(load_extra_op_modules)
    env_mods = os.environ.get("TORCH_TO_NNEF_EXTRA_MODULES")
    if env_mods:
        mods.extend([m.strip() for m in env_mods.split(",") if m.strip()])
    if discover_extra_entrypoints:
        eps = importlib_metadata.entry_points()
        group: T.Iterable[T.Any]
        if hasattr(eps, "select"):
            group = eps.select(group="torch_to_nnef.extras")
        else:
            # importlib.metadata before 3.10 returned a plain dict.
            group = eps.get(  # type: ignore[attr-defined]
                "torch_to_nnef.extras", []
            )
        for ep in group:
            val: str = (
                getattr(ep, "value", None) or getattr(ep, "module", "") or ""
            )
            mod_path = val.split(":", 1)[0]
            if mod_path:
                mods.append(mod_path)
    return dedup_list(mods)


def _import_extra_modules(mods_to_import: T.List[str], strict: bool) -> None:
    if mods_to_import:
        LOGGER.debug("Extra-op handler modules to import: %s", mods_to_import)
    for mod in mods_to_import:
        try:
            importlib.import_module(mod)
            LOGGER.info("Loaded extra op module: %s", mod)
        except (ImportError, ModuleNotFoundError) as err:  # pragma: no cover
            msg = f"Failed to import extra op module '{mod}': {err}"
            if strict:
                raise T2NErrorInvalidArgument(msg) from err
            LOGGER.warning(msg)


def load_extra_ops(
    load_extra_op_modules, discover_extra_entrypoints, strict_extra_imports
):
    """Load requested custom operator handlers before tracing the model."""
    # Disallow custom-op module usage on legacy torch versions that don't
    # expose the `torch.library` surface (authors often define ops at import).
    supports_t2n_custom = (
        torch_version() >= "2.0.0"
        and hasattr(torch, "library")
        and hasattr(torch.library, "Library")
    )
    if not supports_t2n_custom:
        requested = (
            bool(load_extra_op_modules)
            or bool(os.environ.get("TORCH_TO_NNEF_EXTRA_MODULES"))
            or bool(discover_extra_entrypoints)
        )
        if requested:
            raise T2NErrorInvalidArgument(
                "Custom-op handler modules requested but torch < 2.0.0 or "
                "missing torch.library API. Upgrade torch or run without "
                "custom-op modules."
            )
    mods_to_import = _gather_extra_modules(
        load_extra_op_modules, discover_extra_entrypoints
    )
    _import_extra_modules(mods_to_import, strict_extra_imports)
