"""Models the export benchmark measures, all built with random weights.

Each builder seeds torch and returns a ``Case``: nothing is downloaded, so
both checkouts export the same graphs. The well-known architectures follow
their published layouts at full size; their weights are random.
"""

import typing as T
from dataclasses import dataclass, field
from types import SimpleNamespace

import torch
from torch import nn


@dataclass
class Case:
    model: nn.Module
    args: tuple
    # Keyword arguments of export_model_to_nnef besides the target.
    options: dict = field(default_factory=dict)
    dynamic_axes: T.Optional[dict] = None
    # tract's Q4_0 kernels round more than PyTorch's dequantized weights do.
    tolerance: T.Optional[str] = None


def _q40(model: nn.Module, classes=(nn.Linear,)) -> nn.Module:
    # pylint: disable-next=import-outside-toplevel
    from torch_to_nnef.compress import quantize_weights_min_max_Q4_0

    quantize_weights_min_max_Q4_0(model, to_quantize_module_classes=classes)
    return model


def _cnn() -> Case:
    layers = []
    channels = 3
    for width in (32, 64, 64, 128, 128, 256):
        layers += [
            nn.Conv2d(channels, width, 3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.MaxPool2d(2),
        ]
        channels = width
    return Case(nn.Sequential(*layers), (torch.randn(1, 3, 128, 128),))


def _encoder(width, heads, layers) -> nn.Module:
    layer = nn.TransformerEncoderLayer(
        width, heads, 4 * width, batch_first=True
    )
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


def _transformer() -> Case:
    return Case(_encoder(256, 4, 4), (torch.randn(1, 64, 256),))


def _deep_transformer() -> Case:
    # Many small layers: a pass that grows faster than the graph shows here.
    return Case(_encoder(64, 4, 48), (torch.randn(1, 16, 64),))


def _dynamic_transformer() -> Case:
    return Case(
        _encoder(256, 4, 4),
        (torch.randn(1, 64, 256),),
        options={"input_names": ["tokens"], "output_names": ["features"]},
        dynamic_axes={"tokens": {1: "S"}, "features": {1: "S"}},
    )


def _lstm() -> Case:
    return Case(
        nn.LSTM(128, 256, num_layers=2, batch_first=True),
        (torch.randn(1, 50, 128),),
    )


class _StreamingLSTM(nn.Module):
    """One chunk of a stream: the state comes in and goes out."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(128, 256, num_layers=2, batch_first=True)

    def forward(self, x, h_0, c_0):
        features, (h_n, c_n) = self.lstm(x, (h_0, c_0))
        return features, h_n, c_n


def _streaming_lstm() -> Case:
    names = ["chunk", "h_0", "c_0"]
    return Case(
        _StreamingLSTM(),
        (
            torch.randn(1, 10, 128),
            torch.randn(2, 1, 256),
            torch.randn(2, 1, 256),
        ),
        options={
            "input_names": names,
            "output_names": ["features", "h_n", "c_n"],
        },
        dynamic_axes={"chunk": {1: "S"}},
    )


def _quantized_mlp() -> Case:
    model = nn.Sequential(*(nn.Linear(1024, 1024) for _ in range(4)))
    return Case(_q40(model), (torch.randn(1, 1024),), tolerance="very")


def _large_linear() -> Case:
    # 64 MiB of fp32: an export that copies its weights shows here.
    return Case(nn.Linear(4096, 4096), (torch.randn(1, 4096),))


def _conv(c_in, c_out, kernel=1, stride=1) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.SiLU(),
    )


class _C2f(nn.Module):
    """Split, a chain of residual 3x3 pairs, then concatenate every step."""

    def __init__(self, c_in, c_out, depth=1, shortcut=True):
        super().__init__()
        half = c_out // 2
        self.cv1 = _conv(c_in, 2 * half)
        self.cv2 = _conv((2 + depth) * half, c_out)
        self.blocks = nn.ModuleList(
            nn.Sequential(_conv(half, half, 3), _conv(half, half, 3))
            for _ in range(depth)
        )
        self.shortcut = shortcut

    def forward(self, x):
        parts = list(self.cv1(x).chunk(2, 1))
        for block in self.blocks:
            out = block(parts[-1])
            parts.append(parts[-1] + out if self.shortcut else out)
        return self.cv2(torch.cat(parts, 1))


class _SPPF(nn.Module):
    """Three chained 5x5 max pools, concatenated."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.cv1 = _conv(c_in, c_in // 2)
        self.cv2 = _conv(c_in * 2, c_out)
        self.pool = nn.MaxPool2d(5, 1, 2)

    def forward(self, x):
        parts = [self.cv1(x)]
        for _ in range(3):
            parts.append(self.pool(parts[-1]))
        return self.cv2(torch.cat(parts, 1))


class YoloV8n(nn.Module):
    """The YOLOv8n layout: C2f backbone, SPPF, PAN neck, anchor-free head.

    The head decodes boxes (distribution focal loss bins, anchor points and
    strides) and scores the 80 classes; non-maximum suppression is left out,
    as in most exports.
    """

    def __init__(self, classes=80, size=640, bins=16):
        super().__init__()
        self.backbone = nn.ModuleList(
            [
                _conv(3, 16, 3, 2),
                _conv(16, 32, 3, 2),
                _C2f(32, 32),
                _conv(32, 64, 3, 2),
                _C2f(64, 64, 2),
                _conv(64, 128, 3, 2),
                _C2f(128, 128, 2),
                _conv(128, 256, 3, 2),
                _C2f(256, 256),
                _SPPF(256, 256),
            ]
        )
        self.up = nn.Upsample(scale_factor=2.0, mode="nearest")
        self.top_down4 = _C2f(384, 128, shortcut=False)
        self.top_down3 = _C2f(192, 64, shortcut=False)
        self.down3, self.bottom_up4 = (
            _conv(64, 64, 3, 2),
            _C2f(192, 128, shortcut=False),
        )
        self.down4, self.bottom_up5 = (
            _conv(128, 128, 3, 2),
            _C2f(384, 256, shortcut=False),
        )
        self.box = nn.ModuleList(
            nn.Sequential(
                _conv(c, 64, 3), _conv(64, 64, 3), nn.Conv2d(64, 4 * bins, 1)
            )
            for c in (64, 128, 256)
        )
        self.cls = nn.ModuleList(
            nn.Sequential(
                _conv(c, 80, 3), _conv(80, 80, 3), nn.Conv2d(80, classes, 1)
            )
            for c in (64, 128, 256)
        )
        self.bins = bins
        points, strides = [], []
        for stride in (8, 16, 32):
            side = size // stride
            ys, xs = torch.meshgrid(
                torch.arange(side) + 0.5,
                torch.arange(side) + 0.5,
                indexing="ij",
            )
            points.append(torch.stack((xs, ys)).reshape(2, -1))
            strides.append(torch.full((1, side * side), float(stride)))
        self.register_buffer("points", torch.cat(points, 1))
        self.register_buffer("strides", torch.cat(strides, 1))
        self.register_buffer(
            "weights",
            torch.arange(bins, dtype=torch.float32).reshape(1, 1, -1, 1),
        )

    def forward(self, x):
        saved = []
        for layer in self.backbone:
            x = layer(x)
            saved.append(x)
        p4 = self.top_down4(torch.cat((self.up(saved[9]), saved[6]), 1))
        p3 = self.top_down3(torch.cat((self.up(p4), saved[4]), 1))
        p4 = self.bottom_up4(torch.cat((self.down3(p3), p4), 1))
        p5 = self.bottom_up5(torch.cat((self.down4(p4), saved[9]), 1))
        levels = (p3, p4, p5)
        box = _flat_cat(self.box, levels)
        cls = _flat_cat(self.cls, levels)
        spread = box.reshape(1, 4, self.bins, -1).softmax(2)
        left_top, right_bottom = (spread * self.weights).sum(2).chunk(2, 1)
        corners = torch.cat(
            (self.points - left_top, self.points + right_bottom), 1
        )
        return torch.cat((corners * self.strides, cls.sigmoid()), 1)


def _flat_cat(heads, levels):
    outputs = [
        head(x).flatten(2) for head, x in zip(heads, levels, strict=True)
    ]
    return torch.cat(outputs, 2)


def _fold_batch_norms(model: nn.Module) -> nn.Module:
    """Fold each convolution's batch norm into it, as a deployment does."""
    # pylint: disable-next=import-outside-toplevel
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    for module in model.modules():
        if isinstance(module, nn.Sequential) and len(module) == 3:
            conv, norm, _ = module
            if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                module[0] = fuse_conv_bn_eval(conv, norm)
                module[1] = nn.Identity()
    return model


def _yolo(quantized=False) -> Case:
    model = YoloV8n().eval()
    if quantized:
        # tract cannot fold a batch norm into a Q4_0 kernel, so it is folded
        # first. Convolutions whose weights do not split in blocks of 32
        # stay fp32.
        return Case(
            _q40(_fold_batch_norms(model), (nn.Conv2d,)),
            (torch.randn(1, 3, 640, 640),),
            tolerance="very",
        )
    return Case(model, (torch.randn(1, 3, 640, 640),))


class _SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        squeezed = max(8, (channels // 4 + 4) // 8 * 8)
        self.reduce = nn.Conv2d(channels, squeezed, 1)
        self.expand = nn.Conv2d(squeezed, channels, 1)

    def forward(self, x):
        scale = x.mean((2, 3), keepdim=True)
        scale = self.expand(torch.relu(self.reduce(scale)))
        return x * nn.functional.hardsigmoid(scale)


class _InvertedResidual(nn.Module):
    """Expand 1x1, depthwise k x k, squeeze-excite, project 1x1."""

    def __init__(self, c_in, kernel, expanded, c_out, excite, hard, stride):
        super().__init__()
        act = nn.Hardswish if hard else nn.ReLU
        layers = []
        if expanded != c_in:
            layers += [
                nn.Conv2d(c_in, expanded, 1, bias=False),
                nn.BatchNorm2d(expanded),
                act(),
            ]
        layers += [
            nn.Conv2d(
                expanded,
                expanded,
                kernel,
                stride,
                kernel // 2,
                groups=expanded,
                bias=False,
            ),
            nn.BatchNorm2d(expanded),
            act(),
        ]
        if excite:
            layers.append(_SqueezeExcite(expanded))
        layers += [
            nn.Conv2d(expanded, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
        ]
        self.body = nn.Sequential(*layers)
        self.residual = stride == 1 and c_in == c_out

    def forward(self, x):
        out = self.body(x)
        return x + out if self.residual else out


# MobileNetV3-Large: kernel, expanded, out, squeeze-excite, hardswish, stride.
_MOBILENET_V3_LARGE = (
    (3, 16, 16, False, False, 1),
    (3, 64, 24, False, False, 2),
    (3, 72, 24, False, False, 1),
    (5, 72, 40, True, False, 2),
    (5, 120, 40, True, False, 1),
    (5, 120, 40, True, False, 1),
    (3, 240, 80, False, True, 2),
    (3, 200, 80, False, True, 1),
    (3, 184, 80, False, True, 1),
    (3, 184, 80, False, True, 1),
    (3, 480, 112, True, True, 1),
    (3, 672, 112, True, True, 1),
    (5, 672, 160, True, True, 2),
    (5, 960, 160, True, True, 1),
    (5, 960, 160, True, True, 1),
)


def _mobilenet_v3() -> Case:
    """The MobileNetV3-Large layout, with its 1000-class head."""
    layers = [
        nn.Conv2d(3, 16, 3, 2, 1, bias=False),
        nn.BatchNorm2d(16),
        nn.Hardswish(),
    ]
    channels = 16
    for kernel, expanded, out, excite, hard, stride in _MOBILENET_V3_LARGE:
        layers.append(
            _InvertedResidual(
                channels, kernel, expanded, out, excite, hard, stride
            )
        )
        channels = out
    layers += [
        nn.Conv2d(channels, 960, 1, bias=False),
        nn.BatchNorm2d(960),
        nn.Hardswish(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(960, 1280),
        nn.Hardswish(),
        nn.Linear(1280, 1000),
    ]
    return Case(nn.Sequential(*layers), (torch.randn(1, 3, 224, 224),))


def _causal_lm(config, quantized=False, experts=False) -> Case:
    """Export a causal LM the way torch_to_nnef_llm does, without a download.

    ``quantized`` turns the linear and embedding layers to Q4_0 first;
    ``experts`` marks the MoE experts, which the extractor then quantizes.
    """
    # pylint: disable=import-outside-toplevel
    from transformers import AutoModelForCausalLM

    from torch_to_nnef.op.custom_extractors.moe import (
        mark_moe_experts_for_q40,
    )
    from torch_to_nnef_llm.config import HFConfigHelper
    from torch_to_nnef_llm.models.base import BaseCausal

    model = AutoModelForCausalLM.from_config(
        config, attn_implementation="eager"
    ).eval()
    helper = HFConfigHelper(model.config)
    handler = helper.handler
    handler.prepare_model_for_export(model)
    if experts:
        mark_moe_experts_for_q40(model)
    if quantized:
        # With the embeddings, as the LLM CLI's min_max_q4_0_with_embeddings:
        # Linear only would skip a tied lm_head, the largest weight.
        _q40(model, (nn.Linear, nn.Embedding))
    wrapper = BaseCausal(
        model, handler=handler, with_dyn_cache=handler.with_dyn_cache
    )
    spec = handler.build_input_spec(
        # Token ids stand in for a tokenizer, which would need a download.
        tokenizer=lambda *_, **__: SimpleNamespace(
            input_ids=torch.arange(1, 33).reshape(1, -1)
        ),
        config_helper=helper,
        inputs_dtype=torch.float32,
        sample_text="",
        n_input_tokens=1,
        n_past_input_tokens=2,
    )
    return Case(
        wrapper,
        tuple(spec.inputs),
        options={
            "input_names": spec.input_names,
            "output_names": spec.output_names,
        },
        dynamic_axes=spec.dynamic_axes,
        tolerance="very" if quantized or experts else None,
    )


def _gemma3_270m(quantized=False) -> Case:
    """Gemma 3 270M's configuration."""
    # pylint: disable-next=import-outside-toplevel
    from transformers import Gemma3TextConfig

    # pylint: disable-next=unexpected-keyword-arg
    config = Gemma3TextConfig(
        vocab_size=262144,
        hidden_size=640,
        intermediate_size=2048,
        num_hidden_layers=18,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=256,
        query_pre_attn_scalar=256,
        max_position_embeddings=32768,
        sliding_window=512,
        layer_types=[
            "full_attention" if index % 6 == 5 else "sliding_attention"
            for index in range(18)
        ],
    )
    return _causal_lm(config, quantized=quantized)


def _qwen3_moe() -> Case:
    """Qwen3-30B-A3B's layout scaled down: 64 experts, 8 routed per token."""
    # pylint: disable-next=import-outside-toplevel
    from transformers import Qwen3MoeConfig

    # pylint: disable-next=unexpected-keyword-arg
    config = Qwen3MoeConfig(
        vocab_size=32000,
        hidden_size=512,
        intermediate_size=1536,
        moe_intermediate_size=256,
        num_hidden_layers=6,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=64,
        num_experts_per_tok=8,
        norm_topk_prob=True,
    )
    return _causal_lm(config, experts=True)


def _nemotron_h() -> Case:
    """Nemotron-H's hybrid layout scaled down: Mamba-2, MoE and attention."""
    # pylint: disable-next=import-outside-toplevel
    from transformers import NemotronHConfig

    pattern = ["linear_attention", "moe"] * 3 + ["full_attention", "moe"]
    # pylint: disable-next=unexpected-keyword-arg
    config = NemotronHConfig(
        vocab_size=32000,
        hidden_size=512,
        layers_block_type=pattern * 2,
        mamba_num_heads=16,
        mamba_head_dim=64,
        n_groups=4,
        ssm_state_size=64,
        conv_kernel=4,
        chunk_size=64,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=1536,
        moe_intermediate_size=256,
        moe_shared_expert_intermediate_size=512,
        n_routed_experts=32,
        num_experts_per_tok=4,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    return _causal_lm(config)


BUILDERS: T.Dict[str, T.Callable[[], Case]] = {
    "cnn": _cnn,
    "transformer": _transformer,
    "deep_transformer": _deep_transformer,
    "dynamic_transformer": _dynamic_transformer,
    "lstm": _lstm,
    "streaming_lstm": _streaming_lstm,
    "quantized_mlp": _quantized_mlp,
    "large_linear": _large_linear,
    "mobilenet_v3": _mobilenet_v3,
    "yolov8n": _yolo,
    "yolov8n_q40": lambda: _yolo(quantized=True),
    "gemma3_270m": _gemma3_270m,
    "gemma3_270m_q40": lambda: _gemma3_270m(quantized=True),
    "qwen3_moe_q40": _qwen3_moe,
    "nemotron_h": _nemotron_h,
}
# Models that need torch_to_nnef_llm and transformers installed.
NEEDS_LLM = frozenset(
    {"gemma3_270m", "gemma3_270m_q40", "qwen3_moe_q40", "nemotron_h"}
)


def build(name: str) -> Case:
    torch.manual_seed(0)
    return BUILDERS[name]()
