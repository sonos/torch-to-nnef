"""MoE FFN export to tract_moe_ffn operator (tract_transformers extension).

Supports (transformers):
- MoEFFN (reference wrapper)
- MixtralSparseMoeBlock / MistralSparseMoeBlock
- Mistral4MoE (single-group routing, ungated shared expert)
- Gemma4RoutedExperts (gated GELU, folded router/input/output scales)
- GptOssMLP (router + expert biases, interleaved gate/up, clamped SwiGLU)
- Qwen2/Qwen3/Qwen3.5/Qwen3-Next MoE (shared expert decomposed outside)
- OlmoeSparseMoeBlock
- NemotronHMoE (sigmoid routing with a selection bias, relu2 experts,
  ungated relu2 shared expert)

All variants are normalized to the same tract_moe_ffn signature:
    inputs:  x [T,D], wg [E,D], w1 [E,D,H], w2 [E,H,D], w3 [E,D,H],
             optional biases (wg_bias, w1_bias, w3_bias, w2_bias)
    attrs:   k (int), activation (str), gate (softmax_topk | softmax_all |
             sigmoid | sigmoid_norm | raw), optional act_alpha / act_limit
             (clamped SwiGLU), optional expert_layout ("canonical" | "linear")
The optional biases are passed by name, so any subset of them can be given,
with or without w3.
    output:  y [T,D]
The default canonical expert layout matches the signature above. The optional
linear layout stores expert weights in their native linear-filter orientation:
    w1/w3 [E,H,D], w2 [E,D,H]
Layout selection is independent from whether those tensors are quantized.
A shared expert (Qwen2 / Qwen3.5) is emitted as a standard NNEF subgraph
added on top of the routed output, not baked into the op.
"""

import gc
import importlib
import inspect
import logging
import os
import threading
import typing as T
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import nnef
import numpy as np
import torch
from nnef_tools.model import Tensor as NTensor
from torch import nn

from torch_to_nnef import torch_graph as tg
from torch_to_nnef.dtypes import TORCH_DTYPE_TO_TRACT_STR
from torch_to_nnef.exceptions import (
    T2NErrorNotFoundModuleExtractor,
    T2NErrorNotImplemented,
    T2NErrorStrictNNEFSpec,
)
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op import helper
from torch_to_nnef.op.custom_extractors.base import ModuleInfoExtractor
from torch_to_nnef.tensor.offload import OffloadedTensor
from torch_to_nnef.tensor.opaque import OpaqueTensorRef, opaque_to_final_tensor
from torch_to_nnef.tensor.quant import (
    QTensor,
    fp_to_tract_q4_0_with_min_max_calibration,
)

LOGGER = logging.getLogger(__name__)
MOE_FFN_MIN_TRACT_VERSION = "0.23.9"
Q40_BLOCK_LEN = 32
# `sigmoid_norm` gate and `relu2` activation
MOE_FFN_NEMOTRON_H_MIN_TRACT_VERSION = "0.23.11"


class SelectedGatedExperts(nn.Module):
    """Evaluate selected experts without data-dependent Python dispatch.

    Weights use linear-filter layout: gate/up [E, 2H, D], down [E, D, H].
    ``activation(gate, up)`` retains the model's activation, including custom
    softcaps. Gather materializes selected weights before floating-point
    matmuls; this is a portable fallback, not a fused MoE kernel.
    """

    def __init__(self, gate_up_proj, down_proj, activation):
        super().__init__()
        if (
            gate_up_proj.ndim != 3
            or down_proj.ndim != 3
            or gate_up_proj.shape[0] != down_proj.shape[0]
            or gate_up_proj.shape[1] != 2 * down_proj.shape[2]
            or gate_up_proj.shape[2] != down_proj.shape[1]
        ):
            raise ValueError("expected gate/up [E, 2H, D] and down [E, D, H]")
        self.hidden_dim = gate_up_proj.shape[2]
        self.intermediate_dim = down_proj.shape[2]
        # Tract's quantized gather reads rows of a 2-D table. Flatten each
        # expert's matrix into one row, then reshape only the selected rows.
        # These parameter views share storage with the upstream weights.
        self.gate_up_proj = nn.Parameter(
            gate_up_proj.detach().flatten(1), requires_grad=False
        )
        self.down_proj = nn.Parameter(
            down_proj.detach().flatten(1), requires_grad=False
        )
        self.activation = activation

    def forward(self, hidden_states, top_k_index, top_k_weights):
        weights = self.gate_up_proj[top_k_index].reshape(
            *top_k_index.shape, 2 * self.intermediate_dim, self.hidden_dim
        )
        gate_up = torch.matmul(
            weights, hidden_states[:, None, :, None]
        ).squeeze(-1)
        gate, up = gate_up.chunk(2, dim=-1)
        activated = self.activation(gate, up)
        out = torch.matmul(
            self.down_proj[top_k_index].reshape(
                *top_k_index.shape, self.hidden_dim, self.intermediate_dim
            ),
            activated.unsqueeze(-1),
        ).squeeze(-1)
        return (
            (out.float() * top_k_weights.unsqueeze(-1))
            .sum(1)
            .to(hidden_states.dtype)
        )


def _require_silu(activation, context: str) -> None:
    # HF also provides its own SiLU wrapper. Recognize that exact class
    # without making transformers a required import for core-only users.
    activation_type = type(activation)
    if not (
        isinstance(activation, nn.SiLU)
        or activation is torch.nn.functional.silu
        or (
            activation_type.__module__ == "transformers.activations"
            and activation_type.__name__ == "SiLUActivation"
        )
    ):
        raise T2NErrorNotImplemented(
            f"{context} activation {type(activation).__name__} is unsupported "
            "(only SiLU/SwiGLU)"
        )


# ---------------------------------------------------------------------------
# Weight adapters: normalize diverse layouts into unified tensors
# ---------------------------------------------------------------------------


class _MoEWeightAdapter:
    """Base adapter: extract MoE weights from a module into canonical shapes."""

    def __init__(self) -> None:
        self._constant_cache: T.Dict[int, torch.Tensor] = {}

    def _constant(self, tensor: torch.Tensor) -> torch.Tensor:
        """Materialize an export-time constant before taking tensor views."""
        key = (
            id(tensor.opaque_tensor)
            if isinstance(tensor, OpaqueTensorRef)
            else id(tensor)
        )
        if key not in self._constant_cache:
            if isinstance(tensor, OpaqueTensorRef):
                tensor = tensor.opaque_tensor
            self._constant_cache[key] = opaque_to_final_tensor(tensor).detach()
        return self._constant_cache[key]

    def gate_weight(self, m: nn.Module) -> torch.Tensor:
        """Router weight [E, D]."""
        raise T2NErrorNotImplemented()

    def expert_w1(self, m: nn.Module) -> torch.Tensor:
        """Gate projection [E, D, H] (SwiGLU gate branch)."""
        raise T2NErrorNotImplemented()

    def expert_w2(self, m: nn.Module) -> torch.Tensor:
        """Down projection [E, H, D]."""
        raise T2NErrorNotImplemented()

    def expert_w3(self, m: nn.Module) -> torch.Tensor:
        """Up projection [E, D, H] (SwiGLU up branch)."""
        raise T2NErrorNotImplemented()

    def expert_sources(self, m: nn.Module) -> T.Sequence[torch.Tensor]:
        """Raw tensors that feed expert_w1/w2/w3.

        This is used only to detect pre-quantized expert sources. Most adapters
        do not need to override it because split-time quantization is normally
        requested explicitly via the module marker.
        """
        return ()

    def top_k(self, m: nn.Module) -> int:
        raise T2NErrorNotImplemented()

    def activation(self, m: nn.Module) -> str:
        experts = m.experts
        if isinstance(experts, (nn.ModuleList, list, tuple)):
            for expert in experts:
                _require_silu(getattr(expert, "act_fn", None), "routed expert")
        else:
            _require_silu(getattr(experts, "act_fn", None), "routed expert")
        return "swiglu"

    def gate(self, m: nn.Module) -> str:
        """How router logits become top-k gate weights (tract_moe_ffn `gate`).

        One of: "softmax_topk" (softmax over the top-k logits), "softmax_all"
        (softmax over all experts, gather top-k, no renormalization),
        "sigmoid" (per-expert sigmoid), "raw" (raw top-k logits).
        """
        return "softmax_topk"

    def has_w3(self, m: nn.Module) -> bool:
        """Whether this is a gated activation (independent of its name)."""
        return self.activation(m) == "swiglu"

    # Optional biases (None unless the arch has them, e.g. gpt-oss).
    def gate_bias(self, m: nn.Module) -> T.Optional[torch.Tensor]:
        """Router bias [E]."""
        return None

    def expert_w1_bias(self, m: nn.Module) -> T.Optional[torch.Tensor]:
        """Gate projection bias [E, H]."""
        return None

    def expert_w2_bias(self, m: nn.Module) -> T.Optional[torch.Tensor]:
        """Down projection bias [E, D]."""
        return None

    def expert_w3_bias(self, m: nn.Module) -> T.Optional[torch.Tensor]:
        """Up projection bias [E, H]."""
        return None

    # Optional clamped-SwiGLU params (gpt-oss). When act_limit is not None the
    # op uses the clamped activation: gate.clamp(max=limit) /
    # up.clamp(+-limit) / glu = gate*sigmoid(alpha*gate) / out = (up+1)*glu.
    def act_alpha(self, m: nn.Module) -> T.Optional[float]:
        return None

    def act_limit(self, m: nn.Module) -> T.Optional[float]:
        return None

    # Optional always-on shared expert (e.g. Qwen2-MoE / Qwen3.5-MoE):
    #   out = routed_experts(x) + sigmoid(shared_gate(x)) * shared_mlp(x)
    # Returns the raw nn.Linear weights ([out, in], used directly as NNEF
    # linear filters) or None when the arch has no shared expert. Without
    # "gate_proj" the expert is ungated: down(relu(up(x))^2) (NemotronH).
    def shared_expert(
        self, m: nn.Module
    ) -> T.Optional[T.Dict[str, torch.Tensor]]:
        return None


class _MoEFFNAdapter(_MoEWeightAdapter):
    """Adapter for our reference MoEFFN wrapper."""

    def gate_weight(self, m: nn.Module) -> torch.Tensor:
        return m.gate.weight.detach()

    def expert_w1(self, m: nn.Module) -> torch.Tensor:
        return m.w1.detach()

    def expert_w2(self, m: nn.Module) -> torch.Tensor:
        return m.w2.detach()

    def expert_w1_bias(self, m: nn.Module) -> T.Optional[torch.Tensor]:
        return self._constant(m.b1) if m.b1 is not None else None

    def expert_w2_bias(self, m: nn.Module) -> T.Optional[torch.Tensor]:
        return self._constant(m.b2) if m.b2 is not None else None

    def expert_w3(self, m: nn.Module) -> torch.Tensor:
        # MoEFFN has no w3, so duplicate w1 shape as zeros
        # so the SwiGLU gate branch becomes a no-op multiply by 0+silu
        # In practice MoEFFN uses simple activation, not SwiGLU.
        raise T2NErrorNotImplemented(
            "MoEFFN uses simple activation, not SwiGLU. "
            "Use activation attr instead."
        )

    def top_k(self, m: nn.Module) -> int:
        return m.k

    def activation(self, m: nn.Module) -> str:
        return m.activation_name

    def gate(self, m: nn.Module) -> str:
        # MoEFFN's normalize_gates softmaxes the top-k logits; otherwise it
        # uses the raw top-k logits.
        return "softmax_topk" if m.normalize_gates else "raw"


class _MixtralAdapter(_MoEWeightAdapter):
    """Adapter for transformers MixtralSparseMoeBlock.

    Handles two layouts:
    - Legacy (transformers <4.52): ModuleList of experts with w1/w2/w3
      w1=gate_proj, w2=down_proj, w3=up_proj
    - Modern (transformers >=4.52): fused MixtralExperts with
      gate_up_proj [E, 2*H, D] and down_proj [E, D, H]
    """

    def gate_weight(self, m: nn.Module) -> torch.Tensor:
        return m.gate.weight.detach()

    def _is_fused(self, m: nn.Module) -> bool:
        return hasattr(m.experts, "gate_up_proj")

    def _stack_legacy(self, m: nn.Module, attr: str) -> torch.Tensor:
        return torch.stack(
            [self._constant(getattr(e, attr).weight) for e in m.experts]
        )

    def expert_w1(self, m: nn.Module) -> torch.Tensor:
        if self._is_fused(m):
            gate_up = self._constant(m.experts.gate_up_proj)
            half = gate_up.shape[1] // 2
            return gate_up[:, :half, :].transpose(-1, -2)
        # legacy: w1 = gate_proj [H, D] → [E, D, H]
        return self._stack_legacy(m, "w1").transpose(-1, -2)

    def expert_w2(self, m: nn.Module) -> torch.Tensor:
        if self._is_fused(m):
            return self._constant(m.experts.down_proj).transpose(-1, -2)
        # legacy: w2 = down_proj [D, H] → [E, H, D]
        return self._stack_legacy(m, "w2").transpose(-1, -2)

    def expert_w3(self, m: nn.Module) -> torch.Tensor:
        if self._is_fused(m):
            gate_up = self._constant(m.experts.gate_up_proj)
            half = gate_up.shape[1] // 2
            return gate_up[:, half:, :].transpose(-1, -2)
        # legacy: w3 = up_proj [H, D] → [E, D, H]
        return self._stack_legacy(m, "w3").transpose(-1, -2)

    def top_k(self, m: nn.Module) -> int:
        return m.top_k


class _GptOssAdapter(_MoEWeightAdapter):
    """Adapter for transformers GPT-OSS MoE block.

    Handles the modern GptOssMLP (transformers >=4.55: a `router` plus a fused
    `GptOssExperts`) and the older `GptOssSparseMoeBlock` name. gpt-oss differs
    from the generic op in several ways the adapter normalizes:
    - the router carries a bias and lives on `m.router` (older: `m.gate`)
    - experts fuse the gate and up projections INTERLEAVED inside gate_up_proj
      [E, D, 2H] (gate = [..., 0::2], up = [..., 1::2]), and carry biases
    - the activation is a clamped SwiGLU with alpha / limit and a (up + 1) term
    """

    @staticmethod
    def _router(m: nn.Module) -> nn.Module:
        return m.router if hasattr(m, "router") else m.gate

    def _d_model(self, m: nn.Module) -> int:
        return self.gate_weight(m).shape[1]

    def _gate_up(self, m: nn.Module) -> torch.Tensor:
        """gate_up_proj oriented as [E, D, 2H] (contracted axis = D)."""
        gu = self._constant(m.experts.gate_up_proj)
        d_model = self._d_model(m)
        if gu.shape[1] != d_model and gu.shape[2] == d_model:
            gu = gu.transpose(-1, -2)
        return gu

    def gate_weight(self, m: nn.Module) -> torch.Tensor:
        return self._router(m).weight.detach()

    def gate_bias(self, m: nn.Module) -> T.Optional[torch.Tensor]:
        b = getattr(self._router(m), "bias", None)
        return b.detach() if b is not None else None

    def expert_w1(self, m: nn.Module) -> torch.Tensor:
        # gate (activated) branch: interleaved even columns -> [E, D, H]
        return self._gate_up(m)[:, :, 0::2].contiguous()

    def expert_w3(self, m: nn.Module) -> torch.Tensor:
        # up branch: interleaved odd columns -> [E, D, H]
        return self._gate_up(m)[:, :, 1::2].contiguous()

    def expert_w2(self, m: nn.Module) -> torch.Tensor:
        # down_proj is [E, H, D] already (op's w2 layout); orient defensively
        dp = self._constant(m.experts.down_proj)
        d_model = self._d_model(m)
        if dp.shape[2] != d_model and dp.shape[1] == d_model:
            dp = dp.transpose(-1, -2)
        return dp.contiguous()

    def _gate_up_bias(
        self, m: nn.Module
    ) -> T.Tuple[T.Optional[torch.Tensor], T.Optional[torch.Tensor]]:
        b = getattr(m.experts, "gate_up_proj_bias", None)
        if b is None:
            return None, None
        b = self._constant(b)  # [E, 2H] interleaved
        return b[:, 0::2].contiguous(), b[:, 1::2].contiguous()

    def expert_w1_bias(self, m: nn.Module) -> T.Optional[torch.Tensor]:
        return self._gate_up_bias(m)[0]

    def expert_w3_bias(self, m: nn.Module) -> T.Optional[torch.Tensor]:
        return self._gate_up_bias(m)[1]

    def expert_w2_bias(self, m: nn.Module) -> T.Optional[torch.Tensor]:
        b = getattr(m.experts, "down_proj_bias", None)
        return self._constant(b) if b is not None else None

    def top_k(self, m: nn.Module) -> int:
        r = self._router(m)
        if hasattr(r, "top_k"):
            return r.top_k
        return m.top_k

    def gate(self, m: nn.Module) -> str:
        # gpt-oss softmaxes the top-k router logits.
        return "softmax_topk"

    def act_alpha(self, m: nn.Module) -> T.Optional[float]:
        return float(getattr(m.experts, "alpha", 1.702))

    def activation(self, m: nn.Module) -> str:
        # GPT-OSS implements clamped SwiGLU directly, without an act_fn.
        return "swiglu"

    def act_limit(self, m: nn.Module) -> T.Optional[float]:
        return float(getattr(m.experts, "limit", 7.0))


class _QwenMoEAdapter(_MoEWeightAdapter):
    """Adapter for transformers Qwen2MoE / Qwen3.5 MoE.

    Experts are fused tensors: gate_up_proj [E, 2*H, D], down_proj [E, D, H].
    Shared expert is NOT handled here: it is decomposed outside the op.
    """

    def gate_weight(self, m: nn.Module) -> torch.Tensor:
        return m.gate.weight.detach()

    def expert_w1(self, m: nn.Module) -> torch.Tensor:
        # gate_up_proj [E, 2*H, D] → split → gate half [E, H, D] → [E, D, H]
        gate_up = self._constant(m.experts.gate_up_proj)
        half = gate_up.shape[1] // 2
        return gate_up[:, :half, :].transpose(-1, -2)

    def expert_w2(self, m: nn.Module) -> torch.Tensor:
        # down_proj [E, D, H] → [E, H, D]
        return self._constant(m.experts.down_proj).transpose(-1, -2)

    def expert_w3(self, m: nn.Module) -> torch.Tensor:
        # gate_up_proj [E, 2*H, D] → split → up half [E, H, D] → [E, D, H]
        gate_up = self._constant(m.experts.gate_up_proj)
        half = gate_up.shape[1] // 2
        return gate_up[:, half:, :].transpose(-1, -2)

    def top_k(self, m: nn.Module) -> int:
        # transformers <5.x: m.top_k, >=5.x: m.gate.top_k
        if hasattr(m, "top_k"):
            return m.top_k
        return m.gate.top_k

    def shared_expert(
        self, m: nn.Module
    ) -> T.Optional[T.Dict[str, torch.Tensor]]:
        # Qwen2-MoE / Qwen3.5-MoE add a sigmoid-gated shared expert; Qwen3-MoE
        # has none (no shared_expert attribute).
        if not hasattr(m, "shared_expert"):
            return None
        se = m.shared_expert
        # The converter emits the shared expert as silu-SwiGLU; reject any
        # other activation rather than silently exporting wrong maths.
        _require_silu(getattr(se, "act_fn", None), "shared expert")

        def _raw(weight: torch.Tensor) -> torch.Tensor:
            # detach() on a QTensor-like weight decompresses it back to a
            # dense float tensor (QTensor.__torch_function__ never
            # propagates the subclass), silently dropping an export-time
            # quantization. Pass those through untouched.
            if _is_qtensor_like(weight):
                return weight
            return weight.detach()

        return {
            "gate_proj": _raw(se.gate_proj.weight),
            "up_proj": _raw(se.up_proj.weight),
            "down_proj": _raw(se.down_proj.weight),
            "router": _raw(m.shared_expert_gate.weight),
        }

    def gate(self, m: nn.Module) -> str:
        # Qwen / OLMoE routers softmax over ALL experts then take the top-k.
        # With norm_topk_prob the top-k weights are renormalized, which is
        # identical to softmaxing over the top-k logits ("softmax_topk").
        # Without it, the raw softmax-over-all weights are kept ("softmax_all",
        # e.g. OLMoE-1B-7B).
        router = getattr(m, "gate", None)
        norm = getattr(router, "norm_topk_prob", None)
        if norm is None:
            norm = getattr(m, "norm_topk_prob", True)
        return "softmax_topk" if norm else "softmax_all"


class _Mistral4Adapter(_QwenMoEAdapter):
    """Mistral4 routed SwiGLU experts plus an ungated shared expert.

    Group-limited routing and non-unit routed scaling require additional
    operator support; reject them rather than changing the routing math.
    """

    def gate(self, m: nn.Module) -> str:
        config = m.config
        if config.n_group != 1 or config.topk_group != 1:
            raise T2NErrorNotImplemented(
                "Mistral4 grouped routing is unsupported"
            )
        if config.routed_scaling_factor != 1.0:
            raise T2NErrorNotImplemented(
                "Mistral4 routed_scaling_factor must be 1.0"
            )
        return "softmax_topk" if config.norm_topk_prob else "softmax_all"

    def top_k(self, m: nn.Module) -> int:
        return m.config.num_experts_per_tok

    def shared_expert(self, m: nn.Module) -> T.Dict[str, torch.Tensor]:
        shared = m.shared_experts
        _require_silu(getattr(shared, "act_fn", None), "shared expert")
        weights = {}
        for name in ("gate_proj", "up_proj", "down_proj"):
            projection = getattr(shared, name)
            if projection.bias is not None:
                raise T2NErrorNotImplemented(
                    "Mistral4 shared expert biases are unsupported"
                )
            weight = projection.weight
            weights[name] = (
                weight if _is_qtensor_like(weight) else weight.detach()
            )
        return weights


def _rms_eps(norm) -> float:
    # transformers 5.25 renamed Gemma4RMSNorm's `eps` to `variance_epsilon`.
    return getattr(norm, "eps", getattr(norm, "variance_epsilon", None))


class Gemma4RoutedExperts(nn.Module):
    """Gemma4 routing and experts on an unweighted RMS-normalized input.

    The decoder handler groups the original FFN into this export boundary.
    Keep the PyTorch reference unfused; the adapter folds the router scale,
    expert input norm weight, and per-expert output scale during conversion.
    """

    def __init__(self, router, experts, expert_norm):
        super().__init__()
        if _rms_eps(router.norm) != _rms_eps(expert_norm):
            raise T2NErrorNotImplemented("Gemma4 router/expert RMS eps differ")
        self.router = router
        self.experts = experts
        self.expert_norm = expert_norm

    def forward(self, normalized) -> torch.Tensor:
        scores = self.router.proj(
            normalized * self.router.scale * self.router.scalar_root_size
        )
        weights, indices = scores.softmax(-1).topk(
            self.router.config.top_k_experts, dim=-1
        )
        weights = weights / weights.sum(-1, keepdim=True)
        weights = weights * self.router.per_expert_scale[indices]
        expert_input = (
            normalized.float() * self.expert_norm.weight.float()
        ).to(normalized.dtype)
        return self.experts(expert_input, indices, weights)


class _Gemma4Adapter(_QwenMoEAdapter):
    """Fold Gemma4's channel/expert scales before optional quantization."""

    def gate_weight(self, m):
        return (
            self._constant(m.router.proj.weight)
            * self._constant(m.router.scale)
            * m.router.scalar_root_size
        )

    def _input_scale(self, m):
        if any(_is_qtensor_like(w) for w in self.expert_sources(m)):
            raise T2NErrorNotImplemented(
                "Gemma4 scale folding requires floating-point expert weights; "
                "use export-time MoE quantization after folding"
            )
        return self._constant(m.expert_norm.weight).view(1, -1, 1)

    def expert_w1(self, m):
        scale = self._input_scale(m)
        return super().expert_w1(m) * scale

    def expert_w3(self, m):
        scale = self._input_scale(m)
        return super().expert_w3(m) * scale

    def expert_w2(self, m):
        return super().expert_w2(m) * self._constant(
            m.router.per_expert_scale
        ).view(-1, 1, 1)

    def expert_sources(self, m):
        return (m.experts.gate_up_proj, m.experts.down_proj)

    def top_k(self, m):
        return m.router.config.top_k_experts

    def activation(self, m):
        activation = m.experts.act_fn
        if not (
            (
                isinstance(activation, nn.GELU)
                and activation.approximate == "tanh"
            )
            or (
                type(activation).__module__ == "transformers.activations"
                and type(activation).__name__ == "GELUTanh"
            )
        ):
            raise T2NErrorNotImplemented(
                "Gemma4 experts require tanh-approximate GELU"
            )
        return "gelu"

    def has_w3(self, m):
        return True


class _GraniteMoEAdapter(_MoEWeightAdapter):
    """Adapter for transformers GraniteMoeMoE (IBM Granite MoE).

    Same maths as Qwen (concatenated fused gate/up, softmax over top-k logits,
    SiLU SwiGLU), only the attribute names differ. Older Granite exports used
    `input_linear` [E, 2H, D] / `output_linear` [E, D, H] directly on the MoE
    module. Current Transformers stores them under `experts.gate_up_proj` and
    `experts.down_proj`, and the router weight directly under `router.weight`.
    """

    def _gate_up_proj(self, m: nn.Module) -> torch.Tensor:
        if hasattr(m, "input_linear"):
            return m.input_linear.weight
        return m.experts.gate_up_proj

    def _down_proj(self, m: nn.Module) -> torch.Tensor:
        if hasattr(m, "output_linear"):
            return m.output_linear.weight
        return m.experts.down_proj

    def gate_weight(self, m: nn.Module) -> torch.Tensor:
        router = m.router
        if hasattr(router, "layer"):
            return router.layer.weight.detach()
        return router.weight.detach()

    def expert_w1(self, m: nn.Module) -> torch.Tensor:
        input_weight = self._constant(self._gate_up_proj(m))
        half = input_weight.shape[1] // 2
        return input_weight[:, :half, :].transpose(-1, -2)

    def expert_w3(self, m: nn.Module) -> torch.Tensor:
        input_weight = self._constant(self._gate_up_proj(m))
        half = input_weight.shape[1] // 2
        return input_weight[:, half:, :].transpose(-1, -2)

    def expert_w2(self, m: nn.Module) -> torch.Tensor:
        return self._constant(self._down_proj(m)).transpose(-1, -2)

    def expert_sources(self, m: nn.Module) -> T.Sequence[torch.Tensor]:
        return (self._gate_up_proj(m), self._down_proj(m))

    def top_k(self, m: nn.Module) -> int:
        return m.router.top_k

    def activation(self, m: nn.Module) -> str:
        if hasattr(m, "input_linear"):
            _require_silu(getattr(m, "activation", None), "routed expert")
            return "swiglu"
        return super().activation(m)


class _NemotronHAdapter(_MoEWeightAdapter):
    """NemotronH routed experts and shared expert.

    Sigmoid router whose correction bias only biases the pick, renormalized
    top-k weights scaled by `routed_scaling_factor` (folded into w2), stacked
    relu2 experts and an ungated relu2 shared expert.
    """

    @staticmethod
    def _check(m: nn.Module) -> None:
        config = m.config
        if config.topk_group != config.n_group:
            raise T2NErrorNotImplemented(
                "NemotronH group-limited routing (topk_group < n_group) is "
                "unsupported"
            )
        if not config.norm_topk_prob:
            raise T2NErrorNotImplemented(
                "NemotronH routing without norm_topk_prob is unsupported"
            )
        if config.moe_latent_size is not None:
            raise T2NErrorNotImplemented(
                "NemotronH MoE latent projections are unsupported"
            )

    def gate_weight(self, m: nn.Module) -> torch.Tensor:
        # the router runs in f32 whatever the model dtype
        return self._constant(m.gate.weight).float()

    def gate_bias(self, m: nn.Module) -> torch.Tensor:
        return self._constant(m.gate.e_score_correction_bias).float()

    def expert_w1(self, m: nn.Module) -> torch.Tensor:
        self._check(m)
        return self._constant(m.experts.up_proj).transpose(-1, -2)

    def expert_w2(self, m: nn.Module) -> torch.Tensor:
        down = self._constant(m.experts.down_proj)
        scale = m.config.routed_scaling_factor
        if scale != 1.0:
            down = down * scale
        return down.transpose(-1, -2)

    def expert_sources(self, m: nn.Module) -> T.Sequence[torch.Tensor]:
        return (m.experts.up_proj, m.experts.down_proj)

    def top_k(self, m: nn.Module) -> int:
        return int(m.config.num_experts_per_tok)

    def activation(self, m: nn.Module) -> str:
        if m.config.mlp_hidden_act != "relu2":
            raise T2NErrorNotImplemented(
                f"NemotronH expert activation {m.config.mlp_hidden_act!r} "
                "is unsupported (relu2 only)"
            )
        return "relu2"

    def gate(self, m: nn.Module) -> str:
        self._check(m)
        return "sigmoid_norm"

    def shared_expert(self, m: nn.Module) -> T.Dict[str, torch.Tensor]:
        shared = m.shared_experts
        weights = {}
        for name in ("up_proj", "down_proj"):
            projection = getattr(shared, name)
            if projection.bias is not None:
                raise T2NErrorNotImplemented(
                    "NemotronH shared expert biases are unsupported"
                )
            weight = projection.weight
            weights[name] = (
                weight if _is_qtensor_like(weight) else weight.detach()
            )
        return weights


# ---------------------------------------------------------------------------
# Adapter dispatch
# ---------------------------------------------------------------------------

_ADAPTER_BY_CLASSNAME: T.Dict[str, T.Type[_MoEWeightAdapter]] = {
    "MoEFFN": _MoEFFNAdapter,
    # Mixtral / Mistral
    "MixtralSparseMoeBlock": _MixtralAdapter,
    "MistralSparseMoeBlock": _MixtralAdapter,
    "Mistral4MoE": _Mistral4Adapter,
    "Gemma4RoutedExperts": _Gemma4Adapter,
    # GPT-OSS (transformers >=4.55 renamed the block to GptOssMLP)
    "GptOssMLP": _GptOssAdapter,
    "GptOssSparseMoeBlock": _GptOssAdapter,
    # Qwen 2 / 3 / 3.5 / 3-Next MoE (Qwen3NextSparseMoeBlock is structurally
    # identical to Qwen3_5MoeSparseMoeBlock: TopKRouter `gate`, fused
    # experts.gate_up_proj [E,2H,D] / experts.down_proj [E,D,H], sigmoid-gated
    # shared expert).
    "Qwen2MoeSparseMoeBlock": _QwenMoEAdapter,
    "Qwen3MoeSparseMoeBlock": _QwenMoEAdapter,
    "Qwen3_5MoeSparseMoeBlock": _QwenMoEAdapter,
    "Qwen3NextSparseMoeBlock": _QwenMoEAdapter,
    # OLMoE shares the Qwen layout (fused [E, 2H, D] experts, softmax top-k
    # router with norm_topk_prob, no shared expert).
    "OlmoeSparseMoeBlock": _QwenMoEAdapter,
    # IBM Granite MoE: same maths, different attribute names.
    "GraniteMoeMoE": _GraniteMoEAdapter,
    "GraniteMoeSharedMoE": _GraniteMoEAdapter,
    "NemotronHMoE": _NemotronHAdapter,
}


def _get_adapter(module: nn.Module) -> _MoEWeightAdapter:
    cls_name = type(module).__name__
    adapter_cls = _ADAPTER_BY_CLASSNAME.get(cls_name)
    if adapter_cls is None:
        raise T2NErrorNotImplemented(
            f"No MoE weight adapter for '{cls_name}'. "
            f"Supported: {sorted(_ADAPTER_BY_CLASSNAME.keys())}"
        )
    return adapter_cls()


def iter_moe_routers(model: nn.Module) -> T.Iterator[nn.Module]:
    """Yield router submodules of blocks supported by the MoE extractor.

    Include shared-expert gates and nested router projections, without
    materializing expert weights or matching unrelated modules by name.
    """
    for module in model.modules():
        fused = type(module).__name__ in _ADAPTER_BY_CLASSNAME
        selected = isinstance(
            getattr(module, "experts", None), SelectedGatedExperts
        )
        if not (fused or selected):
            continue
        for name in ("gate", "router", "shared_expert_gate"):
            router = getattr(module, name, None)
            if isinstance(router, nn.Module):
                yield router


_EXPERT_LAYOUTS = {"canonical", "linear", "tract_moe_ffn"}


def _routed_expert_params(module: nn.Module) -> T.Iterator[torch.Tensor]:
    """Parameters holding the routed experts of a MoE block.

    The adapter's raw expert sources, when it declares them, and the
    parameters of an ``experts`` submodule, where transformers keeps them.
    """
    adapter_cls = _ADAPTER_BY_CLASSNAME.get(type(module).__name__)
    if adapter_cls is not None:
        yield from adapter_cls().expert_sources(module)
    experts = getattr(module, "experts", None)
    if isinstance(experts, nn.Module):
        yield from experts.parameters()


def mark_moe_experts_for_q40(
    model: nn.Module,
    *,
    quantize_q40: bool = True,
    layout: T.Optional[str] = None,
    module_class_names: T.Optional[T.Collection[str]] = None,
    modules_to_skip: T.Collection[nn.Module] = (),
) -> int:
    """Mark every MoE block of ``model`` for export-time expert handling.

    Sets the module markers the ``tract_moe_ffn`` extractor consumes:
    ``_t2n_quantize_moe_experts_q40`` (quantize expert w1/w2/w3 to tract
    q4_0 min-max AT EXTRACTION, so a large MoE never materializes dense
    float experts) and ``_t2n_moe_expert_layout``.

    By default any module whose class the MoE extractor itself dispatches
    on (i.e. with a registered weight adapter) is marked; pass
    ``module_class_names`` to restrict marking to explicit class names.

    A block is left unmarked when ``modules_to_skip`` names it, a module
    containing it, or a module holding its routed expert weights (such as
    its ``experts``). Naming another submodule, such as a router or a
    shared expert, leaves the routed experts marked.

    Returns the number of modules marked; raises if nothing matched
    (silently exporting dense f16 experts is never what the caller wants),
    but not when every matching block was skipped.
    """
    if layout is not None and layout not in _EXPERT_LAYOUTS:
        raise T2NErrorNotImplemented(
            f"unsupported MoE expert layout {layout!r} "
            f"(expected one of {sorted(_EXPERT_LAYOUTS)})"
        )
    wanted = set(module_class_names) if module_class_names is not None else None
    skipped = {id(sub) for m in modules_to_skip for sub in m.modules()}
    skipped_params = {
        id(param) for m in modules_to_skip for param in m.parameters()
    }
    marked = found = 0
    for module in model.modules():
        cls_name = type(module).__name__
        if wanted is not None:
            if cls_name not in wanted:
                continue
        elif cls_name not in _ADAPTER_BY_CLASSNAME:
            continue
        found += 1
        if id(module) in skipped or any(
            id(param) in skipped_params
            for param in _routed_expert_params(module)
        ):
            continue
        if quantize_q40:
            module._t2n_quantize_moe_experts_q40 = True
        if layout is not None:
            module._t2n_moe_expert_layout = layout
        marked += 1
    if found == 0:
        raise T2NErrorNotImplemented(
            "no MoE module found: wrong transformers class? (looked for "
            f"{sorted(wanted) if wanted is not None else 'any registered'})"
        )
    return marked


# ---------------------------------------------------------------------------
# Reference MoEFFN module (for testing / wrapping custom MoE blocks)
# ---------------------------------------------------------------------------


class MoEFFN(nn.Module):
    """Reference MoE FFN block for export testing.

    For production models use the transformers extractors directly.
    Expert biases are supported in eager execution but rejected on export:
    the operator's positional bias inputs require a SwiGLU expert layout.
    """

    def __init__(
        self,
        num_experts: int,
        d_model: int,
        d_hidden: int,
        k: int = 2,
        activation: str = "silu",
        normalize_gates: bool = True,
        bias: bool = False,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.k = k
        self.activation_name = activation
        self.normalize_gates = normalize_gates

        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.w1 = nn.Parameter(torch.empty(num_experts, d_model, d_hidden))
        self.w2 = nn.Parameter(torch.empty(num_experts, d_hidden, d_model))

        if bias:
            self.b1 = nn.Parameter(torch.zeros(num_experts, d_hidden))
            self.b2 = nn.Parameter(torch.zeros(num_experts, d_model))
        else:
            self.b1 = None
            self.b2 = None

        self._init_weights()

        _activations = {"silu": nn.SiLU(), "gelu": nn.GELU(), "relu": nn.ReLU()}
        if activation not in _activations:
            raise ValueError(f"Unsupported activation: {activation}")
        self.activation = _activations[activation]

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.w1)
        nn.init.kaiming_uniform_(self.w2)
        nn.init.xavier_uniform_(self.gate.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: [T, D] -> [T, D]."""
        t_tokens, d = x.shape
        router_logits = self.gate(x)
        top_k_values, top_k_indices = torch.topk(router_logits, self.k, dim=-1)

        if self.normalize_gates:
            gate_weights = torch.softmax(top_k_values, dim=-1)
        else:
            gate_weights = top_k_values

        output = torch.zeros(t_tokens, d, device=x.device, dtype=x.dtype)

        for ki in range(self.k):
            expert_indices = top_k_indices[:, ki]
            weights = gate_weights[:, ki]

            for eid in range(self.num_experts):
                mask = expert_indices == eid
                if not mask.any():
                    continue

                xi = x[mask]
                h = xi @ self.w1[eid]
                if self.b1 is not None:
                    h = h + self.b1[eid]
                h = self.activation(h)
                yo = h @ self.w2[eid]
                if self.b2 is not None:
                    yo = yo + self.b2[eid]

                output[mask] += weights[mask].unsqueeze(-1) * yo

        return output


# ---------------------------------------------------------------------------
# Core NNEF conversion (shared by all extractors)
# ---------------------------------------------------------------------------


def _emit_shared_expert(
    g,
    name_to_tensor,
    shared,
    input_tensor,
    routed,
    out0,
    x_shape,
    add_weight,
    mk,
    inference_target,
):
    """Add a shared expert, optionally sigmoid-gated, to the routed output.

    out = routed + sigmoid(x @ Wr^T) * down(silu(x @ Wg^T) * (x @ Wu^T)).
    Without a router weight (Mistral4), add the shared MLP output directly.
    Without a gate projection (NemotronH), the expert is down(relu(x @ Wu^T)^2).
    All weights are raw nn.Linear [out, in], used as NNEF linear filters
    (linear computes x @ filter^T) so no transpose is needed.
    """
    # Respect the module dtype: tract materializes einsum operands in the
    # accumulation dtype (a cast on a constant weight is folded into an
    # upcast copy of the weight), so a hardcoded f32 acc silently turned
    # every f16 shared-expert gemv into an f32 one, doubling its weight
    # bandwidth. Accumulate in the weight dtype, exactly like the standard
    # aten::linear path; force_linear_accumulation_in_f32 restores the old
    # behavior on demand.
    weight_dtype = shared["up_proj"].dtype
    acc = TORCH_DTYPE_TO_TRACT_STR[weight_dtype]
    if weight_dtype != torch.float32 and getattr(
        inference_target, "force_linear_accumulation_in_f32", False
    ):
        acc = "f32"

    def emit(op_type, op_inputs, out_t, attribs=None, as_list=False):
        # Most ops (sigmoid/mul/add) take positional inputs; tract_core_einsum
        # reads its operands from a single list-valued `inputs=[...]` argument.
        helper.cast_and_add_nnef_operation(
            name_to_tensor=name_to_tensor,
            graph=g,
            type=op_type,
            inputs=list(op_inputs) if as_list else tuple(op_inputs),
            outputs=(out_t,),
            attribs=attribs or {},
            force_consistent_inputs_shapes=False,
        )
        return out_t

    zero_bias = None

    def _zero_bias():
        # Same trick as the graph-level `null` ref: a producer-less scalar
        # tensor with data is inlined by the NNEF writer as a 0.0 literal.
        nonlocal zero_bias
        if zero_bias is None:
            zero_bias = NTensor(
                g,
                name=f"{out0.name}_se_bias0",
                shape=(),
                dtype=np.float32,
                data=np.zeros(shape=(), dtype=np.float32),
            )
        return zero_bias

    def linear(x_t, weight_data, weight_t, out_t):
        # x @ weight^T with weight [out, in].
        rank = len(x_shape)
        if rank not in (2, 3):
            raise T2NErrorNotImplemented(
                f"shared expert linear expects rank 2 or 3 input, got {rank}"
            )
        if _is_qtensor_like(weight_data):
            # Block-quantized weights go through the NNEF `linear` op, the
            # same path every aten::linear q40 weight takes (tract handles
            # the opaque block-quant filter there; einsum does not).
            w_in = weight_t
            if rank == 3:
                w_in = NTensor(
                    g,
                    name=f"{weight_t.name}_aligned_rank_expanded",
                    dtype=weight_t.dtype,
                    shape=(1,) + tuple(weight_t.shape),
                )
                helper.cast_and_add_nnef_operation(
                    name_to_tensor=name_to_tensor,
                    graph=g,
                    type="unsqueeze",
                    inputs=(weight_t,),
                    outputs=(w_in,),
                    attribs={"axes": [0]},
                    force_consistent_inputs_shapes=False,
                )
            return emit("linear", (x_t, w_in, _zero_bias()), out_t)
        expr = "bij,oj->bio" if rank == 3 else "ij,oj->io"
        return emit(
            "tract_core_einsum",
            [x_t, weight_t],
            out_t,
            attribs={"expr": expr, "acc": acc, "output": ""},
            as_list=True,
        )

    d_model = x_shape[-1]
    hs = shared["up_proj"].shape[0]
    hs_shape = x_shape[:-1] + [hs]
    d_shape = x_shape[:-1] + [d_model]
    one_shape = x_shape[:-1] + [1]

    w_up = add_weight("se_up_proj", shared["up_proj"])
    w_down = add_weight("se_down_proj", shared["down_proj"])
    up_h = linear(
        input_tensor, shared["up_proj"], w_up, mk("se_up_h", hs_shape)
    )
    if "gate_proj" in shared:
        w_gate = add_weight("se_gate_proj", shared["gate_proj"])
        gate_h = linear(
            input_tensor,
            shared["gate_proj"],
            w_gate,
            mk("se_gate_h", hs_shape),
        )
        gate_sig = emit("sigmoid", (gate_h,), mk("se_gate_sig", hs_shape))
        silu_g = emit("mul", (gate_h, gate_sig), mk("se_silu", hs_shape))
        inter = emit("mul", (silu_g, up_h), mk("se_inter", hs_shape))
    else:
        # ungated expert: relu2 is the only activation an adapter returns
        relu_h = emit("relu", (up_h,), mk("se_relu", hs_shape))
        inter = emit("sqr", (relu_h,), mk("se_inter", hs_shape))
    shared_out = linear(
        inter, shared["down_proj"], w_down, mk("se_out", d_shape)
    )
    if "router" in shared:
        w_router = add_weight("se_router", shared["router"])
        logit = linear(
            input_tensor, shared["router"], w_router, mk("se_logit", one_shape)
        )
        gate = emit("sigmoid", (logit,), mk("se_gate", one_shape))
        shared_out = emit("mul", (gate, shared_out), mk("se_gated", d_shape))
    emit("add", (routed, shared_out), out0)


def _is_qtensor_like(tensor: torch.Tensor) -> bool:
    if isinstance(tensor, OpaqueTensorRef):
        tensor = tensor.opaque_tensor
    if isinstance(tensor, QTensor):
        return True
    if not isinstance(tensor, OffloadedTensor):
        return False
    offloaded_type = getattr(tensor, "offloaded_tensor_type", None)
    return isinstance(offloaded_type, type) and issubclass(
        offloaded_type, QTensor
    )


def _should_quantize_expert_weights(moe, adapter) -> bool:
    return bool(getattr(moe, "_t2n_quantize_moe_experts_q40", False)) or any(
        _is_qtensor_like(src) for src in adapter.expert_sources(moe)
    )


def _offloaded_source(tensor) -> T.Optional[OffloadedTensor]:
    if isinstance(tensor, OpaqueTensorRef):
        tensor = tensor.opaque_tensor
    return tensor if isinstance(tensor, OffloadedTensor) else None


def _quantized_expert_spill(moe) -> T.Tuple[bool, T.Optional[Path]]:
    """Whether, and where, to spill quantized experts to disk.

    A block whose weights are offloaded to disk is too large to hold its
    quantized experts in RAM until the archive is written: they are
    spilled next to its weights, so they share their storage and cleanup.
    `T2N_OFFLOAD_QUANTIZED_EXPERTS` overrides this: "1" always spills,
    "0" never does.
    """
    override = os.environ.get("T2N_OFFLOAD_QUANTIZED_EXPERTS")
    if override == "0":
        return False, None
    offloaded = next(
        (
            src
            for src in map(_offloaded_source, moe.parameters())
            if src is not None
        ),
        None,
    )
    if offloaded is not None:
        return True, offloaded.offload_dir
    return override == "1", None


def _maybe_quantize_expert_weight(
    node,
    name: str,
    data: torch.Tensor,
    quantize_experts_q40: bool,
    expert_q40_quantizer,
    expert_q40_quantizer_kwargs,
    spill: T.Tuple[bool, T.Optional[Path]] = (False, None),
) -> torch.Tensor:
    if (
        not quantize_experts_q40
        or name not in {"w1", "w2", "w3"}
        or _is_qtensor_like(data)
    ):
        return data
    if data.shape[-1] % Q40_BLOCK_LEN != 0:
        # Q4_0 blocks run along the last axis: they would straddle rows
        LOGGER.warning(
            "%s %s kept in float: last axis %d is not a multiple of %d",
            node.outputs[0].name,
            name,
            data.shape[-1],
            Q40_BLOCK_LEN,
        )
        return data
    q_data = expert_q40_quantizer(
        data.contiguous(),
        **expert_q40_quantizer_kwargs,
    )
    q_data.nnef_name = f"{node.outputs[0].name}_{name}"
    spill_to_disk, spill_dir = spill
    if spill_to_disk:
        # Spill each freshly quantized expert tensor to disk so a large
        # MoE conversion does not accumulate every QTensor in RAM: the
        # NNEF writer re-materializes them one at a time at archive
        # write. ~40 x 0.45GB held -> ~1 at a time.
        offloaded = OffloadedTensor.from_original_tensor(
            q_data,
            name=q_data.nnef_name,
            offload_dir=spill_dir,
        )
        offloaded.nnef_name = q_data.nnef_name
        del q_data
        gc.collect()
        return offloaded
    return q_data


def _expert_layout(moe) -> str:
    layout = getattr(moe, "_t2n_moe_expert_layout", "canonical")
    if layout == "tract_moe_ffn":
        return "canonical"
    if layout not in {"canonical", "linear"}:
        raise T2NErrorNotImplemented(
            f"unsupported MoE expert layout {layout!r}"
        )
    return layout


def _layout_expert_weight(
    name: str,
    data: torch.Tensor,
    expert_layout: str,
) -> torch.Tensor:
    if expert_layout != "linear" or name not in {"w1", "w2", "w3"}:
        return data
    # Adapters normalize experts to the canonical tract_moe_ffn shapes:
    # w1/w3 [E,D,H], w2 [E,H,D]. The linear layout keeps native nn.Linear
    # storage instead: w1/w3 [E,H,D], w2 [E,D,H]. This is a layout contract,
    # independent from whether the tensors are stored as f32/f16 or quantized.
    return data.transpose(-1, -2)


def _expert_q40_quantizer_config(
    moe,
    quantize_experts_q40_percentile: float,
):
    quantizer = getattr(
        moe,
        "_t2n_quantize_moe_experts_q40_quantizer",
        fp_to_tract_q4_0_with_min_max_calibration,
    )
    kwargs = dict(
        getattr(moe, "_t2n_quantize_moe_experts_q40_kwargs", {}) or {}
    )
    if (
        quantizer is fp_to_tract_q4_0_with_min_max_calibration
        and "percentile" not in kwargs
    ):
        kwargs["percentile"] = quantize_experts_q40_percentile
    return quantizer, kwargs


def _moe_attrs(adapter, moe):
    attrs = {
        "k": adapter.top_k(moe),
        "activation": adapter.activation(moe),
        "gate": adapter.gate(moe),
    }
    act_alpha = adapter.act_alpha(moe)
    act_limit = adapter.act_limit(moe)
    if act_alpha is not None:
        attrs["act_alpha"] = act_alpha
    if act_limit is not None:
        attrs["act_limit"] = act_limit
    layout = _expert_layout(moe)
    if layout != "canonical":
        attrs["expert_layout"] = layout
    return attrs


def _optional_moe_bias_attrs(moe, adapter, add_weight):
    """The optional biases, as named arguments.

    Positionally the fifth input of tract_moe_ffn is w3, so naming them
    allows any subset of biases, with or without w3.
    """
    biases = (
        (adapter.gate_bias(moe), "wg_bias"),
        (adapter.expert_w1_bias(moe), "w1_bias"),
        (adapter.expert_w3_bias(moe), "w3_bias"),
        (adapter.expert_w2_bias(moe), "w2_bias"),
    )
    return {
        label: nnef.Identifier(add_weight(label, bias).name)
        for bias, label in biases
        if bias is not None
    }


def _convert_moe_to_nnef(g, node, name_to_tensor, inference_target):
    """Emit tract_moe_ffn for any supported MoE module."""
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorStrictNNEFSpec(
            "MoE FFN export requires tract inference target "
            "(tract_moe_ffn is a tract extension)"
        )
    if inference_target.version < MOE_FFN_MIN_TRACT_VERSION:
        raise T2NErrorNotImplemented(
            "tract_moe_ffn requires tract >= "
            f"{MOE_FFN_MIN_TRACT_VERSION}; targeted version is "
            f"{inference_target.version}. Select a supported tract target "
            "before exporting MoE modules."
        )

    moe = node.op_ref
    adapter = _get_adapter(moe)
    has_w3 = adapter.has_w3(moe)

    quantize_experts_q40 = _should_quantize_expert_weights(moe, adapter)
    quantize_experts_q40_percentile = float(
        getattr(moe, "_t2n_quantize_moe_experts_q40_percentile", 1.0)
    )
    expert_q40_quantizer, expert_q40_quantizer_kwargs = (
        _expert_q40_quantizer_config(moe, quantize_experts_q40_percentile)
    )
    expert_layout = _expert_layout(moe)
    spill = _quantized_expert_spill(moe)

    def _add_weight(name: str, data: torch.Tensor):
        data = _layout_expert_weight(name, data, expert_layout)
        data = _maybe_quantize_expert_weight(
            node,
            name,
            data,
            quantize_experts_q40,
            expert_q40_quantizer,
            expert_q40_quantizer_kwargs,
            spill,
        )
        wnode = tg.TensorVariable(
            name=f"{node.outputs[0].name}_{name}",
            data=data,
            shape=list(data.shape),
            dtype=data.dtype,
        )
        return helper.get_or_add_tensor_variable_in_nnef(
            g, wnode, name_to_tensor
        )

    input_tensor = helper.get_or_add_tensor_variable_in_nnef(
        g, node.inputs[0], name_to_tensor
    )

    wg = _add_weight("wg", adapter.gate_weight(moe))
    w1 = _add_weight("w1", adapter.expert_w1(moe))
    w2 = _add_weight("w2", adapter.expert_w2(moe))

    inputs = [input_tensor, wg, w1, w2]

    if has_w3:
        w3 = _add_weight("w3", adapter.expert_w3(moe))
        inputs.append(w3)

    attrs = _moe_attrs(adapter, moe)
    if (
        attrs["gate"] == "sigmoid_norm" or attrs["activation"] == "relu2"
    ) and inference_target.version < MOE_FFN_NEMOTRON_H_MIN_TRACT_VERSION:
        raise T2NErrorNotImplemented(
            f"tract_moe_ffn gate {attrs['gate']!r} with activation "
            f"{attrs['activation']!r} requires tract >= "
            f"{MOE_FFN_NEMOTRON_H_MIN_TRACT_VERSION}; targeted version is "
            f"{inference_target.version}."
        )
    attrs.update(_optional_moe_bias_attrs(moe, adapter, _add_weight))

    # tract_moe_ffn is single-output (the routed hidden states). Some modules
    # (e.g. gpt-oss GptOssMLP) also return router_scores as a second output,
    # but transformers discards it at inference (`hidden_states, _ = mlp(...)`)
    # so it has no consumers. Map only node.outputs[0] and ignore any trailing
    # router output.
    if len(node.outputs) > 1:
        LOGGER.debug(
            "%s has %d outputs; mapping output[0] and ignoring the "
            "inference-unused router output(s)",
            type(moe).__name__,
            len(node.outputs),
        )

    shared = adapter.shared_expert(moe)

    out0 = helper.add_tensor_variable_node_as_nnef_tensor(
        g, node.outputs[0], name_to_tensor, prevent_variable=True
    )
    base = out0.name
    np_dtype = input_tensor.dtype
    x_shape = list(input_tensor.shape)

    def _mk(suffix, shape):
        return NTensor(
            g, name=f"{base}_{suffix}", dtype=np_dtype, shape=tuple(shape)
        )

    # The routed experts go to the final output directly, unless a shared
    # expert must be added on top (Qwen2 / Qwen3.5), in which case they go to
    # an intermediate tensor.
    routed = _mk("routed", out0.shape) if shared is not None else out0

    # tract_moe_ffn takes intentionally heterogeneous-rank inputs: x is
    # [T, D] (or [B, S, D]), the gate is [E, D], and the expert weights are
    # [E, D, H]. The generic rank-aligner would left-pad the lower-rank
    # operands with a leading 1 to match the 3D weights, turning a 2D x into
    # [1, T, D] and producing a 3D output that no longer matches the 2D
    # PyTorch reference. Disable it so the op sees the ranks it expects.
    helper.cast_and_add_nnef_operation(
        name_to_tensor=name_to_tensor,
        graph=g,
        type="tract_moe_ffn",
        inputs=tuple(inputs),
        outputs=(routed,),
        attribs=attrs,
        force_consistent_inputs_shapes=False,
    )

    if shared is not None:
        _emit_shared_expert(
            g,
            name_to_tensor,
            shared,
            input_tensor,
            routed,
            out0,
            x_shape,
            _add_weight,
            _mk,
            inference_target,
        )
        return ["tract_transformers", "tract_core"]

    return ["tract_transformers"]


# ---------------------------------------------------------------------------
# Extractors (one per MODULE_CLASS, all delegate to _convert_moe_to_nnef)
# ---------------------------------------------------------------------------


class _MoETrace(torch.autograd.Function):
    """Keep a recognizable prim::PythonOp even for inline module.forward().

    JIT records the original module as a non-tensor argument. The clone
    must never be lowered on its own. Normal module calls go through the
    registered extractor, inline calls use the same module and emitter.
    """

    @staticmethod
    def forward(ctx, hidden, module):
        # MoEFFN writes into a fresh contiguous buffer. Preserving a
        # transposed input's strides would break downstream view calls.
        if isinstance(module, MoEFFN):
            return hidden.clone(memory_format=torch.contiguous_format)
        return hidden.clone()


_MOE_TRACE_LOCK = threading.RLock()


def _returns_hidden_only(module_cls) -> bool:
    """Whether *module_cls* does not declare a non-tensor forward result.

    The trace substitute returns one tensor. A release that turns the
    block into `(hidden, router_logits)` and says so in its annotation
    would make callers unpack that tensor along dim 0, so such a block
    keeps its real trace instead. An unannotated forward is trusted, as
    `_HIDDEN_ONLY` lists only blocks verified to return one tensor.
    """
    annotation = inspect.signature(module_cls.forward).return_annotation
    if annotation in (
        inspect.Signature.empty,
        torch.Tensor,
        "torch.Tensor",
        "Tensor",
    ):
        return True
    LOGGER.debug(
        "%s.forward is annotated %r, not a single tensor: tracing its real "
        "forward",
        module_cls.__name__,
        annotation,
    )
    return False


def _computation_attr(module) -> T.Optional[str]:
    """Attribute holding *module*'s own computation, None when overridden.

    An instance `forward` normally replaces the class math, and its real
    graph must be traced. Two exceptions keep the class math: the class
    forward itself bound on the instance, and accelerate hooks, which set
    an instance `forward` that runs `pre_forward`, the original bound
    `_old_forward`, then `post_forward`, so the math lives in
    `_old_forward`.
    """
    own = vars(module)
    if "forward" not in own or _is_class_forward(own["forward"], module):
        # A bound class forward left on the instance, for example by
        # accelerate's `remove_hook_from_module`, keeps the class math.
        return "forward"
    if "_hf_hook" in own and _is_class_forward(own.get("_old_forward"), module):
        return "_old_forward"
    return None


def _is_class_forward(method, module) -> bool:
    return (
        getattr(method, "__self__", None) is module
        and getattr(method, "__func__", None) is type(module).forward
    )


def _trace_forward(module, attr):
    original = getattr(module, attr)
    owner = threading.current_thread()

    def forward(*args, **kwargs):
        if threading.current_thread() is owner and torch.jit.is_tracing():
            if len(args) == 1 and not kwargs:
                return _MoETrace.apply(args[0], module)
            if not args and len(kwargs) == 1:
                return _MoETrace.apply(next(iter(kwargs.values())), module)
        return original(*args, **kwargs)

    return forward


class MoEFFNExtractor(ModuleInfoExtractor):
    """Extractor for the reference MoEFFN wrapper."""

    MODULE_CLASS: T.Type[nn.Module] = MoEFFN
    SKIP_SHAPE_REPLAY = True
    # Only verified single-output blocks. Other families can return a
    # tuple (sometimes depending on the transformers version) and keep
    # their real trace so JIT sees the caller's actual Python interface.
    # A block annotated with a non-tensor result is skipped too, see
    # `_returns_hidden_only`.
    _HIDDEN_ONLY = {
        "MoEFFN",
        "Gemma4RoutedExperts",
        "NemotronHMoE",
        "Mistral4MoE",
    }

    @classmethod
    @contextmanager
    def capture_for_nnef(cls, root):
        """Substitute eligible MoEs for the duration of one NNEF JIT trace."""
        # pylint: disable-next=import-outside-toplevel
        from torch_to_nnef.torch_graph.ir_module_tracer import CHECK_TRACE

        if CHECK_TRACE:
            # check_trace compares the trace with the original forward.
            yield
            return
        registry = cls.get_registry()
        blocks = [
            m
            for m in root.modules()
            if type(m).__name__ in cls._HIDDEN_ONLY
            and issubclass(registry.get(type(m), object), cls)
            and _returns_hidden_only(type(m))
        ]
        with ExitStack() as stack:
            if blocks:
                # Concurrent patches of a shared instance must unwind in
                # order. Other threads still execute its original forward.
                stack.enter_context(_MOE_TRACE_LOCK)
            for block in blocks:
                # Check under the lock, after any concurrent capture has
                # restored the instance. Its own forward can change the math.
                attr = _computation_attr(block)
                if attr is None:
                    continue
                # Behind an accelerate hook, keep the hook's device and
                # offload handling around the substitute.
                stack.enter_context(
                    patch.object(block, attr, _trace_forward(block, attr))
                )
            yield

    @staticmethod
    def inline_trace_module(node):
        """Recover only our own marker when JIT inlined module.forward()."""
        if node.pyobj() != _MoETrace.apply:
            raise T2NErrorNotImplemented(
                f"Unsupported PythonOp {node.pyname()}"
            )
        (module,) = node.scalar_args()
        return module

    def _generate_in_torch_graph(
        self, torch_graph, provided_inputs, provided_outputs
    ):
        # A normal module call still reaches the class-based extractor
        # after tracing. Parse an instance override's actual graph instead.
        module = torch_graph.tracer.mod
        if _computation_attr(module) is None:
            raise T2NErrorNotFoundModuleExtractor(type(module))
        super()._generate_in_torch_graph(
            torch_graph, provided_inputs, provided_outputs
        )

    def _infer_outputs(self, torch_graph, provided_outputs, o_args):
        bound = self._bind_traced_outputs(
            torch_graph, provided_outputs, o_args[0]
        )
        if bound is not None:
            return bound
        LOGGER.debug(
            "%s: traced outputs do not identify the routed hidden states, "
            "falling back to an eager call for output shapes",
            self._cname_slug,
        )
        return super()._infer_outputs(torch_graph, provided_outputs, o_args)

    def _bind_traced_outputs(self, torch_graph, provided_outputs, hidden):
        """Bind outputs from the traced call boundary, without running it.

        Returns `(boundary_ordered, python_ordered)` like
        `_extract_outputs`, or None when the routed hidden states (python
        output 0, which `_convert_moe_to_nnef` writes) cannot be told apart
        from the other outputs by their traced type alone, or when an
        integer or boolean output needs the eager replay anyway. Beyond
        output 0, python order keeps the boundary order.

        The boundary follows JIT escape order, not python return order: a
        router-logits output computed first also escapes first. JIT may
        also prune unused router outputs. Read `tracer.torch_graph`, so
        `forward1` etc. of shared blocks resolve to their own call.
        """
        values = list(torch_graph.tracer.torch_graph.outputs())
        if len(values) == 1 and values[0].type().kind() == "TupleType":
            values = list(values[0].node().inputs())
        bound = provided_outputs or []
        if len(bound) == 1 and isinstance(bound[0], tg.ir_data.TupleTensors):
            bound = bound[0].data
        traced = [tg.TensorVariable.parse(value) for value in values]
        if any(t.dtype is not None and t.needs_trace_values for t in traced):
            # The replay then realises them against the eager results in
            # python return order, which only the eager path recovers.
            return None
        if len(traced) == 1:
            # The only output is the routed one, which keeps the input type,
            # unless JIT kept only a router output used by the caller.
            if traced[0].shape is not None and list(traced[0].shape) != list(
                hidden.shape
            ):
                return None
            traced[0].shape = traced[0].shape or list(hidden.shape)
            traced[0].dtype = traced[0].dtype or hidden.dtype
            hidden_ix = 0
        else:
            if any(t.shape is None or t.dtype is None for t in traced):
                return None
            matches = [
                idx
                for idx, t in enumerate(traced)
                if list(t.shape) == list(hidden.shape)
                and t.dtype == hidden.dtype
            ]
            if len(matches) != 1:
                return None
            hidden_ix = matches[0]
        outputs = []
        for idx, spec in enumerate(traced):
            if idx < len(bound):
                output = bound[idx]
                if output.shape is None:
                    output.shape = spec.shape
                if output.dtype is None:
                    output.dtype = spec.dtype
            else:
                output = spec
                output.name = f"{self._cname_slug}_output_{idx}"
            outputs.append(output)
        python_order = [outputs[hidden_ix]] + [
            out for idx, out in enumerate(outputs) if idx != hidden_ix
        ]
        return outputs, python_order

    def convert_to_nnef(
        self,
        g,
        node,
        name_to_tensor,
        null_ref,
        torch_graph,
        inference_target,
        **kw,
    ):
        return _convert_moe_to_nnef(g, node, name_to_tensor, inference_target)


class Gemma4RoutedExpertsExtractor(MoEFFNExtractor):
    """Export the Gemma4 boundary installed by the decoder handler."""

    MODULE_CLASS = Gemma4RoutedExperts


# ---------------------------------------------------------------------------
# Lazy registration of transformers MoE classes
# ---------------------------------------------------------------------------


def _try_register(import_path: str, class_name: str):
    """Try to import a transformers MoE class and register an extractor."""
    try:
        mod = importlib.import_module(import_path)
        moe_cls = getattr(mod, class_name)

        extractor_cls = type(
            f"{class_name}Extractor",
            (MoEFFNExtractor,),
            {"MODULE_CLASS": moe_cls},
        )
        # class creation triggers metaclass registration
        LOGGER.debug("Registered %s extractor", class_name)
        return extractor_cls
    except (ImportError, AttributeError, RuntimeError) as err:
        LOGGER.debug(
            "Could not register optional %s.%s MoE extractor: %s",
            import_path,
            class_name,
            err,
        )
        return None


def _register_all_transformers_moe():
    _candidates = [
        ("transformers.models.mistral4.modeling_mistral4", "Mistral4MoE"),
        (
            "transformers.models.mixtral.modeling_mixtral",
            "MixtralSparseMoeBlock",
        ),
        (
            "transformers.models.gpt_oss.modeling_gpt_oss",
            "GptOssMLP",
        ),
        (
            "transformers.models.gpt_oss.modeling_gpt_oss",
            "GptOssSparseMoeBlock",
        ),
        (
            "transformers.models.qwen2_moe.modeling_qwen2_moe",
            "Qwen2MoeSparseMoeBlock",
        ),
        (
            "transformers.models.qwen3_moe.modeling_qwen3_moe",
            "Qwen3MoeSparseMoeBlock",
        ),
        (
            "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
            "Qwen3_5MoeSparseMoeBlock",
        ),
        (
            "transformers.models.qwen3_next.modeling_qwen3_next",
            "Qwen3NextSparseMoeBlock",
        ),
        (
            "transformers.models.olmoe.modeling_olmoe",
            "OlmoeSparseMoeBlock",
        ),
        (
            "transformers.models.granitemoe.modeling_granitemoe",
            "GraniteMoeMoE",
        ),
        (
            "transformers.models.granitemoeshared.modeling_granitemoeshared",
            "GraniteMoeSharedMoE",
        ),
        (
            "transformers.models.nemotron_h.modeling_nemotron_h",
            "NemotronHMoE",
        ),
    ]
    for import_path, class_name in _candidates:
        _try_register(import_path, class_name)


_register_all_transformers_moe()
