import collections
import types
import typing as T

import pytest
import torch

from torch_to_nnef.remodeler import prepare_subnet_export
from torch_to_nnef.remodeler.adapter import BoundaryAdapter


class _Dummy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_names = ["a"]
        self.output_names = ["o"]

    def forward(self, x):  # pragma: no cover - not used in this test
        return x


def test_dynamic_axes_symbol_renames_applied():
    m = _Dummy().eval()
    # External example with rank 2, dynamic axes declared on input 'a'
    ex = [torch.zeros(1, 2, dtype=torch.float32)]
    dyn = {"a": {0: "B", 1: "U"}}
    # Rename sources: B -> BATCH
    rename = {"BATCH": ["B"]}
    ba = BoundaryAdapter(
        m,
        "s",
        ex,
        dyn,
        collapse_by_input={},
        binds_by_input={},
        renamed_map=rename,
        outputs_keep=[],
    )
    out_dyn = ba.dynamic_shapes_for_export()
    assert out_dyn["a"][0] == "BATCH"
    assert out_dyn["a"][1] == "U"


# ---------------------------------------------------------------------------
# Output collapse_dims tests
# ---------------------------------------------------------------------------


class _BatchedOutput(torch.nn.Module):
    """Returns a [1, C, T] tensor (batch=1 at axis 0)."""

    def __init__(self):
        super().__init__()
        self.input_names = ["x"]
        self.output_names = ["out"]

    def forward(self, x):
        return x.unsqueeze(0)  # add batch dim


def test_output_collapse_dims_squeezes_batch():
    m = _BatchedOutput().eval()
    ex = [torch.zeros(2, 4, dtype=torch.float32)]
    ba = BoundaryAdapter(
        m,
        "s",
        ex,
        {},
        collapse_by_input={},
        outputs_keep=[],
        output_collapse_dims={"out": [0]},
    )
    result = ba(torch.zeros(2, 4))
    assert result.shape == (2, 4), f"Expected (2, 4), got {result.shape}"


def test_output_collapse_dims_no_squeeze_when_not_one():
    """If the axis is not size 1, squeeze must not remove it."""

    class _NoCollapse(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_names = ["x"]
            self.output_names = ["out"]

        def forward(self, x):
            return x  # shape stays [3, 4], axis 0 is not 1

    m = _NoCollapse().eval()
    ex = [torch.zeros(3, 4)]
    ba = BoundaryAdapter(
        m,
        "s",
        ex,
        {},
        collapse_by_input={},
        outputs_keep=[],
        output_collapse_dims={"out": [0]},
    )
    result = ba(torch.zeros(3, 4))
    assert result.shape == (3, 4), f"Expected (3, 4), got {result.shape}"


class _TwoOutputs(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_names = ["x"]
        self.output_names = ["feat", "length"]

    def forward(self, x):
        return x.unsqueeze(0), torch.tensor([x.shape[1]]).unsqueeze(0)


def test_output_collapse_dims_multiple_outputs():
    m = _TwoOutputs().eval()
    ex = [torch.zeros(2, 4)]
    ba = BoundaryAdapter(
        m,
        "s",
        ex,
        {},
        collapse_by_input={},
        outputs_keep=[],
        output_collapse_dims={"feat": [0], "length": [0]},
    )
    feat, length = ba(torch.zeros(2, 4))
    assert feat.shape == (2, 4), f"feat: expected (2, 4), got {feat.shape}"
    assert length.shape == (1,), f"length: expected (1,), got {length.shape}"


def test_output_collapse_dims_selective():
    """Only squeeze outputs that are configured, leave others untouched."""
    m = _TwoOutputs().eval()
    ex = [torch.zeros(2, 4)]
    ba = BoundaryAdapter(
        m,
        "s",
        ex,
        {},
        collapse_by_input={},
        outputs_keep=[],
        output_collapse_dims={"feat": [0]},  # only feat, not length
    )
    feat, length = ba(torch.zeros(2, 4))
    assert feat.shape == (2, 4)
    assert length.shape == (1, 1), (
        f"length should keep batch: got {length.shape}"
    )


# ---------------------------------------------------------------------------
# outputs_keep validation & filtering tests
# ---------------------------------------------------------------------------


def test_outputs_keep_unknown_name_silently_skipped():
    """outputs_keep with a name not in flat outputs just skips it.

    Validation is done upstream by validate_registry_against_signatures,
    not by BoundaryAdapter itself (to avoid a forward pass at init).
    """
    m = _TwoOutputs().eval()
    ex = [torch.zeros(2, 4)]
    ba = BoundaryAdapter(
        m,
        "dec",
        ex,
        {},
        collapse_by_input={},
        outputs_keep=["feat", "bad_name"],
    )
    # bad_name is simply not matched: only feat is returned
    result = ba(torch.zeros(2, 4))
    assert isinstance(result, tuple)
    assert len(result) == 1


def test_outputs_keep_filters_output_names():
    """output_names property must reflect outputs_keep filtering."""
    m = _TwoOutputs().eval()
    ex = [torch.zeros(2, 4)]
    ba = BoundaryAdapter(
        m,
        "s",
        ex,
        {},
        collapse_by_input={},
        outputs_keep=["feat"],
    )
    assert ba.output_names == ["feat"]


def test_outputs_keep_filters_forward():
    """forward() must return only kept outputs."""
    m = _TwoOutputs().eval()
    ex = [torch.zeros(2, 4)]
    ba = BoundaryAdapter(
        m,
        "s",
        ex,
        {},
        collapse_by_input={},
        outputs_keep=["feat"],
        output_collapse_dims={"feat": [0]},
    )
    result = ba(torch.zeros(2, 4))
    # Should return a single-element tuple (only feat, batch-squeezed)
    assert isinstance(result, tuple)
    assert len(result) == 1
    assert result[0].shape == (2, 4)


# ---------------------------------------------------------------------------
# Container output flattening via outputs_keep
# ---------------------------------------------------------------------------


class _TupleOutput(torch.nn.Module):
    """Model returning (tensor, (tensor, tensor))."""

    def __init__(self):
        super().__init__()
        self.input_names = ["x"]
        self.output_names = ["logits", "states"]

    def forward(self, x):
        return x + 1, (x + 2, x + 3)


def test_outputs_keep_flattens_container_outputs():
    """outputs_keep should reference flattened names for container outputs."""
    m = _TupleOutput().eval()
    ex = [torch.zeros(2, 4)]
    ba = BoundaryAdapter(
        m,
        "dec",
        ex,
        {},
        collapse_by_input={},
        outputs_keep=["logits", "states_0"],
    )
    assert ba.output_names == ["logits", "states_0"]
    result = ba(torch.zeros(2, 4))
    assert isinstance(result, tuple)
    assert len(result) == 2
    # logits = x + 1, states_0 = x + 2
    assert torch.allclose(result[0], torch.ones(2, 4))
    assert torch.allclose(result[1], torch.full((2, 4), 2.0))


def test_outputs_keep_flattens_all_container_elements():
    """Keeping all flat names returns all flat tensors."""
    m = _TupleOutput().eval()
    ex = [torch.zeros(2, 4)]
    ba = BoundaryAdapter(
        m,
        "dec",
        ex,
        {},
        collapse_by_input={},
        outputs_keep=["logits", "states_0", "states_1"],
    )
    assert ba.output_names == ["logits", "states_0", "states_1"]
    result = ba(torch.zeros(2, 4))
    assert isinstance(result, tuple)
    assert len(result) == 3


def test_outputs_keep_raw_container_name_returns_nothing():
    """Using raw container name 'states' (not flat) matches no output."""
    m = _TupleOutput().eval()
    ex = [torch.zeros(2, 4)]
    ba = BoundaryAdapter(
        m,
        "dec",
        ex,
        {},
        collapse_by_input={},
        outputs_keep=["logits", "states"],
    )
    # 'states' is not a flat name: only 'logits' matches
    result = ba(torch.zeros(2, 4))
    assert isinstance(result, tuple)
    assert len(result) == 1


# ---------------------------------------------------------------------------
# Extension symbol-rename tests
# ---------------------------------------------------------------------------


def _fake_registry(*, renamed, extensions, eval_symbols=None):
    """Minimal stand-in exposing the attributes prepare_subnet_export reads."""
    return types.SimpleNamespace(
        eval_symbols_per_input=eval_symbols or {},
        renamed_symbols_per_subnet=renamed,
        outputs_keep_per_subnet={},
        input_collapse_dims={},
        bind_to_dim={},
        output_collapse_dims={},
        extensions_per_subnet=extensions,
    )


def test_user_extensions_get_symbol_renames_applied():
    """User-provided extensions must honor ``renamed_symbols`` (regression).

    A shape config that renames AUDIO_SIGNAL__TIME -> S while also declaring
    ``extensions: [tract_assert AUDIO_SIGNAL__TIME<=39993]`` used to emit the
    assertion with the un-renamed symbol, referencing a symbol tract never
    declares.
    """
    reg = _fake_registry(
        renamed={"encoder": {"S": ["AUDIO_SIGNAL__TIME"]}},
        extensions={"encoder": ["tract_assert AUDIO_SIGNAL__TIME<=39993"]},
    )
    prepared = prepare_subnet_export(
        model=torch.nn.Identity(),
        test_input=[torch.zeros(1, 128, 16)],
        input_names=["audio_signal"],
        output_names=["outputs"],
        subnet_name="encoder",
        dyn={"audio_signal": {2: "AUDIO_SIGNAL__TIME"}},
        custom_extensions=["tract_assert AUDIO_SIGNAL__TIME >= 1"],
        axis_registry=reg,
    )
    exts = prepared.custom_extensions
    assert "tract_assert S<=39993" in exts
    assert "tract_assert S >= 1" in exts
    assert not any("AUDIO_SIGNAL__TIME" in e for e in exts)


def test_eval_symbol_pinned_axis_drops_its_auto_assertion():
    """An eval-symbol-pinned axis must not keep its auto assertion (regression).

    ``eval_symbols`` pins a dynamic axis (e.g. ``TARGETS__TIME`` for
    single-step RNN-T decoding) to a concrete size, so it becomes a static
    dim in every tensor shape. The auto-generated
    ``tract_assert TARGETS__TIME >= 1`` for that axis used to survive
    regardless, shipping a permanently vestigial assertion that tract
    (>= 0.23.4) warns about as "constrains symbol(s) absent from every
    tensor shape".
    """
    reg = _fake_registry(
        renamed={},
        extensions={},
        eval_symbols={"decoder.targets": {"TARGETS__TIME": 1}},
    )
    prepared = prepare_subnet_export(
        model=torch.nn.Identity(),
        test_input=[torch.zeros(1, 1, dtype=torch.float32)],
        input_names=["targets"],
        output_names=["targets"],
        subnet_name="decoder",
        dyn={"targets": {0: "TARGETS__BATCH", 1: "TARGETS__TIME"}},
        custom_extensions=[
            "tract_assert TARGETS__TIME >= 1",
            "tract_assert TARGETS__BATCH >= 1",
        ],
        axis_registry=reg,
    )
    exts = prepared.custom_extensions
    assert "tract_assert TARGETS__BATCH >= 1" in exts
    assert not any("TARGETS__TIME" in e for e in exts)
    assert 1 not in prepared.dyn["targets"]


def test_eval_symbol_pinned_axis_also_drops_user_declared_extension():
    """A user/slug-declared extension naming a pinned axis is dropped too.

    The same staleness as above, but for a hand-written or slug-registry
    ``extensions:`` entry rather than an auto-generated one: it is dropped
    when it names the pinned symbol verbatim, not by requiring every
    identifier it mentions to be a known axis (see the next test).
    """
    reg = _fake_registry(
        renamed={},
        extensions={"decoder": ["tract_assert TARGETS__TIME<=384"]},
        eval_symbols={"decoder.targets": {"TARGETS__TIME": 1}},
    )
    prepared = prepare_subnet_export(
        model=torch.nn.Identity(),
        test_input=[torch.zeros(1, 1, dtype=torch.float32)],
        input_names=["targets"],
        output_names=["targets"],
        subnet_name="decoder",
        dyn={"targets": {0: "TARGETS__BATCH", 1: "TARGETS__TIME"}},
        custom_extensions=["tract_assert TARGETS__BATCH >= 1"],
        axis_registry=reg,
    )
    exts = prepared.custom_extensions
    assert "tract_assert TARGETS__BATCH >= 1" in exts
    assert not any("TARGETS__TIME" in e for e in exts)


def test_user_declared_extension_with_label_is_not_wrongly_dropped():
    """A labeled extension survives even though its label isn't an axis.

    ``packages/llm/torch_to_nnef_llm/exporter.py`` ships extensions like
    ``tract_assert tg: S==1`` (a label, ``tg``, prefixing the constraint).
    Requiring every identifier in a user-declared assertion to be a known
    ``dyn`` axis would drop this outright since ``TG`` is not one: only an
    assertion naming a symbol this subnet's ``eval_symbols`` actually
    pinned static should be dropped (regression, see previous test).
    """
    reg = _fake_registry(
        renamed={},
        extensions={"decoder": ["tract_assert tg: TARGETS__BATCH==1"]},
        eval_symbols={"decoder.targets": {"TARGETS__TIME": 1}},
    )
    prepared = prepare_subnet_export(
        model=torch.nn.Identity(),
        test_input=[torch.zeros(1, 1, dtype=torch.float32)],
        input_names=["targets"],
        output_names=["targets"],
        subnet_name="decoder",
        dyn={"targets": {0: "TARGETS__BATCH", 1: "TARGETS__TIME"}},
        custom_extensions=[],
        axis_registry=reg,
    )
    assert "tract_assert tg: TARGETS__BATCH==1" in prepared.custom_extensions


@pytest.mark.parametrize("keep", [[], ["states_0", "states_1"]])
def test_output_collapse_nested_states(keep):
    """Flat output names must also squeeze tensors inside a state tuple."""

    class Decoder(torch.nn.Module):
        input_names = ["x"]
        output_names = ["out", "states"]

        def forward(self, x):
            return x + 1, (x.unsqueeze(1), (x + 2).unsqueeze(1))

    value = torch.randn(2, 4)
    adapter = BoundaryAdapter(
        Decoder(),
        "decoder",
        [value],
        {},
        {},
        outputs_keep=keep,
        output_collapse_dims={"states_0": [1], "states_1": [1]},
    )
    actual = adapter(value)
    states = actual if keep else actual[1]
    torch.testing.assert_close(states[0], value)
    torch.testing.assert_close(states[1], value + 2)
    if not keep:
        torch.testing.assert_close(actual[0], value + 1)


def test_output_collapse_unnamed_root_uses_bare_indices():
    """An empty root name gives `0`, `1_0`, like the output flattening."""

    class Decoder(torch.nn.Module):
        input_names = ["x"]
        output_names = [""]

        def forward(self, x):
            # One output under an empty name: its items are `0`, `1_0`, `1_1`.
            return ((x.unsqueeze(1), (x.unsqueeze(1), x.unsqueeze(1))),)

    value = torch.randn(2, 4)
    adapter = BoundaryAdapter(
        Decoder(),
        "decoder",
        [value],
        {},
        {},
        outputs_keep=[],
        output_collapse_dims={"0": [1], "1_0": [1]},
    )
    ((first, (nested, untouched)),) = adapter(value)
    torch.testing.assert_close(first, value)
    torch.testing.assert_close(nested, value)
    assert untouched.shape == (2, 1, 4)


@pytest.mark.parametrize("kind", ["list", "dict"])
def test_output_collapse_keeps_container_type(kind):
    class Decoder(torch.nn.Module):
        input_names = ["x"]
        output_names = ["a", "b"] if kind == "list" else ["o"]

        def forward(self, x):
            if kind == "list":
                return [x.unsqueeze(1), x]
            return {"a": x.unsqueeze(1), "b": x}

    value = torch.randn(2, 4)
    adapter = BoundaryAdapter(
        Decoder(),
        "decoder",
        [value],
        {},
        {},
        outputs_keep=[],
        output_collapse_dims={"a": [1]} if kind == "list" else {"o_a": [1]},
    )
    actual = adapter(value)
    if kind == "list":
        assert isinstance(actual, list)
        torch.testing.assert_close(actual[0], value)
    else:
        # Mapping outputs pass through unchanged, as before collapse support.
        assert isinstance(actual, dict)
        assert actual["a"].shape == (2, 1, 4)


class _NamedOut(T.NamedTuple):
    a: torch.Tensor
    b: torch.Tensor


@pytest.mark.parametrize("kind", ["namedtuple", "int", "object"])
def test_output_collapse_other_output_types(kind):
    class Box:
        def __init__(self, value):
            self.value = value

    class Decoder(torch.nn.Module):
        input_names = ["x"]
        output_names = ["a", "b"] if kind == "namedtuple" else ["o"]

        def forward(self, x):
            if kind == "namedtuple":
                return _NamedOut(x.unsqueeze(1), x)
            if kind == "int":
                return 3
            return Box(x.unsqueeze(1))

    value = torch.randn(2, 4)
    adapter = BoundaryAdapter(
        Decoder(),
        "decoder",
        [value],
        {},
        {},
        outputs_keep=[],
        output_collapse_dims={"a": [1], "o": [1]},
    )
    actual = adapter(value)
    if kind == "namedtuple":
        assert isinstance(actual, _NamedOut)
        torch.testing.assert_close(actual.a, value)
        torch.testing.assert_close(actual.b, value)
    elif kind == "int":
        assert actual == 3
    else:
        assert actual.value.shape == (2, 1, 4)


class _TupleSub(tuple):
    pass


class _VarargTuple(tuple):
    def __new__(cls, *items):
        return super().__new__(cls, items)


class _CustomNewNamed(_NamedOut):
    """A namedtuple subclass whose constructor takes one argument."""

    def __new__(cls, pair):
        return super().__new__(cls, *pair)


class _RaisingList(list):
    """A list subclass that refuses to be built again after the forward."""

    frozen = False

    def __init__(self, *args):
        if type(self).frozen:
            raise ValueError("cannot rebuild")
        super().__init__(*args)


class _ListSub(list):
    pass


class _NoUpdateDict(collections.OrderedDict):
    """Mimics `ModelOutput`, whose `update` raises."""

    def update(self, *args, **kwargs):
        raise RuntimeError("update is not supported")


@pytest.mark.parametrize(
    "kind",
    [
        "namedtuple",
        "tuple_subclass",
        "vararg_tuple",
        "custom_new_namedtuple",
        "list_subclass",
        "raising_list",
        "no_update_dict",
        "empty",
    ],
)
def test_output_collapse_keeps_nested_structures(kind):
    class Decoder(torch.nn.Module):
        input_names = ["x"]
        output_names = ["o", "s"]

        def forward(self, x):
            if kind == "namedtuple":
                return x.unsqueeze(1), _NamedOut(x.unsqueeze(1), x)
            if kind == "tuple_subclass":
                return x.unsqueeze(1), _TupleSub((x.unsqueeze(1), x))
            if kind == "vararg_tuple":
                return x.unsqueeze(1), _VarargTuple(x.unsqueeze(1), x)
            if kind == "custom_new_namedtuple":
                return x.unsqueeze(1), _CustomNewNamed((x.unsqueeze(1), x))
            if kind == "list_subclass":
                return x.unsqueeze(1), _ListSub([x.unsqueeze(1), x])
            if kind == "raising_list":
                _RaisingList.frozen = False
                states = _RaisingList([x.unsqueeze(1), x])
                _RaisingList.frozen = True
                return x.unsqueeze(1), states
            if kind == "no_update_dict":
                return x.unsqueeze(1), (_NoUpdateDict(h=x.unsqueeze(1)),)
            return x.unsqueeze(1), ()

    value = torch.randn(2, 4)
    adapter = BoundaryAdapter(
        Decoder(),
        "decoder",
        [value],
        {},
        {},
        outputs_keep=[],
        output_collapse_dims={"o": [1], "s_0": [1], "s_0_h": [1]},
    )
    out, nested = adapter(value)
    torch.testing.assert_close(out, value)
    if kind == "empty":
        assert nested == ()
        return
    if kind == "no_update_dict":
        (mapping,) = nested
        assert isinstance(mapping, _NoUpdateDict)
        torch.testing.assert_close(mapping["h"], value)
        return
    expected_type = {
        "namedtuple": _NamedOut,
        "tuple_subclass": tuple,
        "vararg_tuple": tuple,
        "custom_new_namedtuple": _CustomNewNamed,
        "list_subclass": list,
        "raising_list": list,
    }[kind]
    assert type(nested) is expected_type
    assert len(nested) == 2
    torch.testing.assert_close(nested[0], value)
    torch.testing.assert_close(nested[1], value)


class _ConstructorError(Exception):
    pass


def _rejecting_init(error):
    def init(self, *args):
        if type(self).frozen:
            raise error
        super(type(self), self).__init__(*args)

    return init


def _rejecting_new(error):
    def new(cls, *args):
        if cls.frozen:
            raise error
        return super(cls, cls).__new__(cls, *args)

    return new


@pytest.mark.parametrize(
    "error",
    [
        AssertionError("bad length"),
        IndexError("tuple index out of range"),
        AttributeError("no attribute 'foo'"),
        RuntimeError("broken constructor"),
        KeyError("missing"),
        _ConstructorError("library specific"),
        TypeError("bad signature"),
    ],
    ids=lambda error: type(error).__name__,
)
@pytest.mark.parametrize("base", [list, tuple])
def test_output_collapse_never_calls_unknown_constructors(base, error):
    """Unknown subclasses become plain containers, whatever they raise."""
    hook = "__init__" if base is list else "__new__"
    factory = _rejecting_init if base is list else _rejecting_new
    container = type(
        "Rejecting", (base,), {"frozen": False, hook: factory(error)}
    )

    class Decoder(torch.nn.Module):
        input_names = ["x"]
        output_names = ["o", "s"]

        def forward(self, x):
            container.frozen = False
            states = container([x.unsqueeze(1), x])
            container.frozen = True
            return x, states

    value = torch.randn(2, 4)
    adapter = BoundaryAdapter(
        Decoder(),
        "decoder",
        [value],
        {},
        {},
        outputs_keep=[],
        output_collapse_dims={"s_0": [1]},
    )
    _, states = adapter(value)
    assert type(states) is base
    torch.testing.assert_close(states[0], value)
    torch.testing.assert_close(states[1], value)


class _OverridingNamed(_NamedOut):
    """A namedtuple subclass whose `_make` and `__init__` reject the rebuild."""

    @classmethod
    def _make(cls, iterable, extra):
        raise TypeError("custom _make")

    def __init__(self, *args):
        if getattr(type(self), "frozen", False):
            raise RuntimeError("custom __init__")


def test_output_collapse_skips_namedtuple_overrides():
    class Decoder(torch.nn.Module):
        input_names = ["x"]
        output_names = ["o", "s"]

        def forward(self, x):
            _OverridingNamed.frozen = False
            states = _OverridingNamed(x.unsqueeze(1), x)
            _OverridingNamed.frozen = True
            return x, states

    value = torch.randn(2, 4)
    adapter = BoundaryAdapter(
        Decoder(),
        "decoder",
        [value],
        {},
        {},
        outputs_keep=[],
        output_collapse_dims={"s_0": [1]},
    )
    _, states = adapter(value)
    assert type(states) is _OverridingNamed
    torch.testing.assert_close(states[0], value)
    torch.testing.assert_close(states[1], value)


def test_output_collapse_rebuilds_nested_special_containers():
    class Decoder(torch.nn.Module):
        input_names = ["x"]
        output_names = ["o", "d", "m"]

        def forward(self, x):
            states = collections.defaultdict(list, {"h": x.unsqueeze(1)})
            return x, states, torch.max(x.unsqueeze(1), dim=0)

    value = torch.randn(2, 4)
    adapter = BoundaryAdapter(
        Decoder(),
        "decoder",
        [value],
        {},
        {},
        outputs_keep=[],
        output_collapse_dims={"d_h": [1], "m_0": [0]},
    )
    _, states, maxed = adapter(value)
    assert isinstance(states, collections.defaultdict)
    torch.testing.assert_close(states["h"], value)
    assert type(maxed).__name__ == "max"
    assert maxed.values.shape == (4,)


class _VarargList(list):
    def __init__(self, *items):
        super().__init__(items)


def test_output_collapse_keeps_originals_and_default_names():
    class Decoder(torch.nn.Module):
        input_names = ["x"]
        output_names = ["o"]

        def forward(self, x):
            self.states = {"h": x.unsqueeze(1)}
            self.items = _VarargList(x.unsqueeze(1), x)
            # More outputs than names: the extra ones are `output_{i}`.
            self.out = (x, self.states, self.items, x.unsqueeze(1))
            return self.out

    value = torch.randn(2, 4)
    decoder = Decoder()
    adapter = BoundaryAdapter(
        decoder,
        "decoder",
        [value],
        {},
        {},
        outputs_keep=[],
        output_collapse_dims={
            "output_1_h": [1],
            "output_2_0": [1],
            "output_3": [1],
        },
    )
    _, states, items, last = adapter(value)
    torch.testing.assert_close(states["h"], value)
    assert type(items) is list
    torch.testing.assert_close(items[0], value)
    torch.testing.assert_close(last, value)
    # The model's own containers are left untouched.
    assert decoder.states["h"].shape == (2, 1, 4)
    assert decoder.items[0].shape == (2, 1, 4)


def test_output_collapse_returns_unmatched_outputs_unchanged():
    class Decoder(torch.nn.Module):
        input_names = ["x"]
        output_names = ["o", "s"]

        def forward(self, x):
            self.out = (x.unsqueeze(1), (x, [x]))
            return self.out

    value = torch.randn(2, 4)
    decoder = Decoder()
    adapter = BoundaryAdapter(
        decoder,
        "decoder",
        [value],
        {},
        {},
        outputs_keep=[],
        output_collapse_dims={"s_1_0": [1]},
    )
    assert adapter(value) is decoder.out
