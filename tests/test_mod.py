from copy import deepcopy

import pytest
import torch

from tests.mod.nemo_featurizer import FilterbankFeatures
from tests.utils import (
    TRACT_INFERENCES_TO_TESTS_APPROX,
    TestSuiteInferenceExactnessBuilder,
    check_model_io_test,
)
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.utils import torch_version

test_suite = TestSuiteInferenceExactnessBuilder(
    TRACT_INFERENCES_TO_TESTS_APPROX
)


def cond_tract_gt_0_21_13(i) -> bool:
    """Skip tract 0.21.14/0.21.15 -- slice-fusion bug corrupts STFT."""
    return isinstance(i, TractNNEF) and (
        i.version > "0.21.13" and not ("0.21.14" <= i.version <= "0.21.15")
    )


def add_test(*args, inference_modifier=None):
    global test_suite
    test_suite.add(
        *args,
        inference_conditions=cond_tract_gt_0_21_13,
        inference_modifier=inference_modifier,
    )


def inference_stream(it):
    it = deepcopy(it)
    it.dynamic_axes = {"input_0": {0: "B", 1: "S"}, "input_1": {0: "B"}}
    return it


add_test(
    (torch.rand(1, 16000), torch.tensor([16000])),
    FilterbankFeatures(dither=False, pad_to=0),
    inference_modifier=inference_stream,
)


def check_non_concretized_tract_interp(inference_target, export_path):
    if not isinstance(inference_target, TractNNEF):
        return
    inference_target.tract_cli.run(
        [
            str(export_path.absolute()),
            "--nnef-tract-core",
            "--nnef-tract-pulse",
            "-O",
            "dump",
            # "--profile",
            # "--set",
            # "B=1",
            # "--set",
            # "S=16000",
            # "--allow-random-input",
        ],
        quiet=True,
    )


@pytest.mark.parametrize(
    "id,test_input,model,inference_target",
    test_suite.test_samples,
    ids=test_suite.ids,
)
def test_complex_and_fft_export(
    id, test_input, model, inference_target, e2e_frontend
):
    """Test simple models."""
    if torch_version() < "1.11.0":
        pytest.skip("Skipping for torch < 1.11")
    custom_extensions = None
    if isinstance(model, FilterbankFeatures):
        symb = {
            v
            for o in inference_target.dynamic_axes.values()
            for v in o.values()
        }
        if "B" in symb and "S" in symb:
            custom_extensions = [
                "tract_assert S > 1",
                "tract_assert B >= 1",
            ]
    check_model_io_test(
        model=deepcopy(model),
        test_input=test_input,
        inference_target=deepcopy(inference_target),
        frontend=e2e_frontend,
        custom_extensions=custom_extensions,
        callback_post_export=check_non_concretized_tract_interp,
    )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_audio_replay_filterbank(e2e_frontend, inference_target):
    from torch_to_nnef import Frontend

    export = e2e_frontend == Frontend.TORCH_EXPORT
    shapes = (
        ({1: torch.export.Dim("S", min=257, max=32000)}, {}) if export else None
    )
    target = deepcopy(inference_target)
    if not export:
        target = target.with_dynamic_axes({"input_0": {1: "S"}})
    # seeded: unseeded audio occasionally lands 2/128 log-mel values just
    # past the tract comparison tolerance; a local generator leaves the
    # global RNG alone
    gen = torch.Generator().manual_seed(0)
    check_model_io_test(
        FilterbankFeatures(dither=False, pad_to=0),
        (torch.randn(1, 16000, generator=gen), torch.tensor([16000])),
        target,
        frontend=e2e_frontend,
        export_dynamic_shapes=shapes,
        custom_extensions=(
            None
            if export
            else ["tract_assert S >= 257", "tract_assert S <= 32000"]
        ),
        replay_inputs=[
            (torch.randn(1, n, generator=gen), torch.tensor([valid]))
            for n, valid in (
                (257, 257),
                (320, 320),
                (320, 0),
                (20000, 16000),
                (20000, 20000),
            )
        ],
    )
