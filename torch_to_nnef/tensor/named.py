import logging
import warnings

import torch
from torch._tensor import _convert
from torch.jit import TracerWarning
from torch.overrides import get_default_nowrap_functions

from torch_to_nnef.exceptions import (
    T2NErrorNotImplemented,
    T2NErrorOpaqueTraceBoundary,
)
from torch_to_nnef.utils import (
    get_parent_module_and_param_name,
    select_ctx_disable_torch_fn,
)

LOGGER = logging.getLogger(__name__)


def find_fake_mode(*containers):
    """Return the ``FakeTensorMode`` of any fake operand, else ``None``.

    Opaque float weights are traced as ``FakeTensor`` placeholders (see
    ``torch_to_nnef.tensor.opaque._fake_trace_tensor``). A fake tensor's
    dispatch only works while its owning mode is active, so when such a
    tensor meets a :class:`NamedTensor` (which drops out of the subclass
    dispatch) the bare op raises ``TypeError: unsupported operand``. We
    re-activate the mode around the op to let the two compose.
    """
    # Older supported torch versions do not provide FakeTensor.
    try:
        from torch._subclasses.fake_tensor import (  # pylint: disable=import-outside-toplevel
            FakeTensor,
        )
    except ImportError:
        return None
    for container in containers:
        for value in container:
            if isinstance(value, FakeTensor):
                return value.fake_mode
    return None


# Operations that may write an operand in place, by name: in-place methods
# end with one underscore (`add_`, `copy_`, `index_put_`), augmented
# assignment and item assignment are dunders.
_WRITING_DUNDERS = frozenset(
    {
        "__setitem__",
        "__iadd__",
        "__isub__",
        "__imul__",
        "__imatmul__",
        "__itruediv__",
        "__ifloordiv__",
        "__imod__",
        "__ipow__",
        "__iand__",
        "__ior__",
        "__ixor__",
        "__ilshift__",
        "__irshift__",
    }
)
# Normalizations that update their running statistics in place.
_STATS_UPDATING = frozenset(
    {
        "batch_norm",
        "instance_norm",
        "native_batch_norm",
        "_native_batch_norm_legit",
    }
)


# Lookups that renormalize the rows they read in place when given `max_norm`.
_RENORMALIZING = frozenset({"embedding", "embedding_bag"})


def _may_write(func, kwargs) -> bool:
    """Tell whether an operation may write to one of its operands."""
    # An operator from `torch.ops` says so in its schema, custom ones too.
    if getattr(getattr(func, "_schema", None), "is_mutable", False):
        return True
    # An overload is named after its operator and overload: `add_.Tensor`.
    name = getattr(func, "__name__", "").split(".", maxsplit=1)[0]
    if name.endswith("_") and not name.endswith("__"):
        return True
    if name in _WRITING_DUNDERS or name in _STATS_UPDATING:
        return True
    if name in _RENORMALIZING and kwargs.get("max_norm") is not None:
        return True
    return kwargs.get("out") is not None or bool(kwargs.get("inplace"))


def _storage_ptr(tensor):
    """Address of a tensor's memory, or None when it has none."""
    try:
        if hasattr(tensor, "untyped_storage"):
            ptr = tensor.untyped_storage().data_ptr()
        else:  # torch < 2.0
            ptr = tensor.storage().data_ptr()
    except (RuntimeError, NotImplementedError, AttributeError, TypeError):
        # Fake, meta and some subclass tensors have no addressable storage.
        return None
    # Empty storages all report address 0.
    return ptr or None


def _aliases(ret, shared, cls):
    """Plain tensors in a result that view a wrapped tensor's memory."""
    if isinstance(ret, torch.Tensor):
        if not isinstance(ret, cls) and _storage_ptr(ret) in shared:
            return [ret]
        return []
    if type(ret) in (tuple, list):
        return [alias for item in ret for alias in _aliases(item, shared, cls)]
    return []


def _storage_nbytes(tensor) -> int:
    if hasattr(tensor, "untyped_storage"):
        return tensor.untyped_storage().nbytes()
    return tensor.storage().nbytes()  # torch < 2.0


def _is_expanded(tensor) -> bool:
    """Tell whether a view spans more elements than its memory holds."""
    return tensor.numel() * tensor.element_size() > _storage_nbytes(tensor)


def _copy_aliases(ret, shared, cls):
    """Copy plain results that view a wrapped tensor's memory."""
    if isinstance(ret, torch.Tensor):
        if not isinstance(ret, cls) and _storage_ptr(ret) in shared:
            return ret.clone()
        return ret
    if type(ret) in (tuple, list):
        return type(ret)(_copy_aliases(item, shared, cls) for item in ret)
    return ret


class NamedTensor(torch.Tensor):
    """Tensor enriched with name attribute."""

    @staticmethod
    def __new__(
        cls,
        fp_tensor,
        *args,
        nnef_name,
        **kwargs,
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=TracerWarning)
            try:
                return super().__new__(cls, fp_tensor, *args, **kwargs)
            except TypeError:  # legacy mode
                legacy_tensor = fp_tensor.as_subclass(cls)
                legacy_tensor.__dict__["_fp_tensor"] = fp_tensor
                legacy_tensor.__dict__["nnef_name"] = nnef_name
                assert legacy_tensor.dtype == fp_tensor.dtype
                assert legacy_tensor.shape == fp_tensor.shape
                return legacy_tensor

    def __init__(
        self,
        fp_tensor: torch.Tensor,
        nnef_name: str,
    ):
        super().__init__()
        self._fp_tensor = fp_tensor
        self.nnef_name = nnef_name

    def __hash__(self):
        return self._fp_tensor.__hash__()

    @property
    def data(self):
        """Very important to keep access to all special attr of NamedTensor."""
        return self

    @data.setter
    def data(self, new_data):
        raise T2NErrorNotImplemented(
            f"Trying to alter a TensorRef.data: {self}"
        )

    def detach(self):
        # need overwrite since nn.Paramater use it at __new__
        LOGGER.debug("NamedTensor does not support detach")
        return self

    def requires_grad_(self, mode=False):
        # need overwrite since nn.Paramater use it at __new__
        LOGGER.debug("NamedTensor does not support requires_grad")
        return self

    def __repr__(self) -> str:
        return f"{super().__repr__()[:-1]}, nnef_name='{self.nnef_name}')"

    @property
    def dtype(self) -> torch.dtype:
        return self._fp_tensor.dtype

    @property
    def shape(self) -> torch.Size:
        return self._fp_tensor.shape

    def clone(self, *args, **kwargs):
        return self.__class__(
            torch.Tensor.clone(self, *args, **kwargs),
            nnef_name=self.nnef_name,
        )

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        """Custom __torch_function__.

        This __torch_function__ implementation wraps subclasses such that
        methods called on subclasses return a subclass instance instead of
        a ``torch.Tensor`` instance.
        we modify it so it's always reference torch.Tensor.
        """
        if kwargs is None:
            kwargs = {}

        with select_ctx_disable_torch_fn():
            # An opaque float weight is traced as a ``FakeTensor`` placeholder.
            # Fake dispatch (``__torch_dispatch__``) rejects a ``NamedTensor``
            # operand outright, so when a fake tensor is present we must hand
            # ``func`` the plain underlying tensor rather than a re-wrapped
            # ``NamedTensor`` clone, and re-activate the fake mode so the op
            # resolves (plain tensors resolve fine either way under meta).
            fake_mode = find_fake_mode(args, kwargs.values())
            if (
                fake_mode is not None
                and torch._C._get_tracing_state() is not None
            ):
                # Fail before FakeTensor's real-to-fake view conversion enters
                # JIT bookkeeping. Its internal assertion can corrupt later
                # traces in the same process; catching it afterward is too late.
                names = [
                    getattr(value, "nnef_name", "<unnamed>")
                    for value in (*args, *kwargs.values())
                    if isinstance(value, cls)
                ]
                raise T2NErrorOpaqueTraceBoundary(
                    f"fake activation reached real named operands {names} "
                    f"in {getattr(func, '__name__', type(func).__name__)}"
                )

            # A NamedTensor shares the memory of the model's tensor, so only
            # an operation that may write to it gets a clone: reads run on
            # the shared memory and copy nothing. An inference tensor is
            # still cloned outside inference mode, where autograd cannot
            # use it.
            writes = _may_write(func, kwargs)
            inference_outside = not torch.is_inference_mode_enabled()

            def _prepare(value):
                if not isinstance(value, cls):
                    return value
                if writes or (inference_outside and value.is_inference()):
                    value = value.clone()
                if fake_mode is not None:
                    return value.as_subclass(torch.Tensor)
                return value

            def _prepare_copy(value):
                return value.clone() if isinstance(value, cls) else value

            new_args = [_prepare(a) for a in args]
            new_kwargs = {k: _prepare(v) for k, v in kwargs.items()}
            if fake_mode is not None:
                with fake_mode:
                    ret = func(*new_args, **new_kwargs)
            else:
                ret = func(*new_args, **new_kwargs)
            if func in get_default_nowrap_functions():
                return ret
            if not writes and fake_mode is None:
                # A view of the shared memory, such as `weight.t()` or
                # `cache[:, :n]`, could be written in place later without
                # passing through here: hand out a copy of the view only.
                shared = {
                    _storage_ptr(value)
                    for value in (*new_args, *new_kwargs.values())
                    if isinstance(value, cls)
                }
                shared.discard(None)
                aliases = _aliases(ret, shared, cls) if shared else []
                if any(_is_expanded(alias) for alias in aliases):
                    # A broadcast view, such as `cls_token.expand(B, -1, -1)`:
                    # copying it would allocate every repeated row. Run the
                    # operation again on copies of the operands, which are
                    # smaller, and keep its layout.
                    ret = func(
                        *[_prepare_copy(a) for a in new_args],
                        **{k: _prepare_copy(v) for k, v in new_kwargs.items()},
                    )
                elif aliases:
                    ret = _copy_aliases(ret, shared, cls)
            # important modification
            # do not propagate this NamedTensor
            result = _convert(ret, torch.Tensor)
            # Python stores the result of self.buffer += x back in the slot.
            # Remember which buffer this in-place operation cloned, even
            # across repeated updates. Keep the clone for subsequent reads.
            if (
                new_args
                and ret is new_args[0]
                and new_args[0] is not args[0]
                and isinstance(args[0], cls)
                and isinstance(result, cls)
            ):
                result._inplace_source = getattr(
                    args[0], "_inplace_source", args[0]._fp_tensor
                )
            return result


def get_or_add_named_tensor(
    ids_to_ntensor, ref_mod, attr_name, full_name, data
):
    weight_id = id(getattr(ref_mod, attr_name))
    if weight_id in ids_to_ntensor:
        named_tensor = ids_to_ntensor[weight_id]
        LOGGER.info(
            "detected shared weight between: '%s' and '%s'",
            named_tensor.nnef_name,
            full_name,
        )
    else:
        named_tensor = NamedTensor(data, nnef_name=full_name)
        ids_to_ntensor[weight_id] = named_tensor
    return named_tensor


def apply_name_to_tensor_in_module(model: torch.nn.Module):
    """Transform torch.Tensor or Parameters into NamedTensor.

    This is applied at export time of `torch_to_nnef`
    Just before doing any tracing and allow to keep
    variable naming identical to PyTorch one

    This consistent naming unlock subsequent manipulations
    such as LORA applications @ inference or such.

    """
    # pylint: disable-next=import-outside-toplevel
    from torch_to_nnef.tensor.opaque import OpaqueTensor, OpaqueTensorRef

    # pylint: disable-next=import-outside-toplevel
    from torch_to_nnef.tensor.updater import ModTensorUpdater

    skip_tensor_types = (OpaqueTensorRef, OpaqueTensor)

    mod_tensor_updater = ModTensorUpdater(
        model,
        add_buffers=True,
        add_unregistred_tensor=True,
    )
    LOGGER.debug("started to apply NamedTensor")
    for names in list(mod_tensor_updater.id_to_names.values()):
        name = list(names)[0]
        ref_mod, local_name = get_parent_module_and_param_name(model, name)
        ref = getattr(ref_mod, local_name)
        if isinstance(ref, skip_tensor_types):
            continue
        LOGGER.debug("apply NamedTensor: %s", name)
        named_tensor = NamedTensor(ref, nnef_name=name)
        mod_tensor_updater.update_by_ref(ref, named_tensor)
    LOGGER.debug("sucessfull to apply NamedTensor everywhere")
