from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import nn


VALID_SITE_KINDS = frozenset(
    {"resid_post", "attn_head_out", "attn_out", "mlp_neuron", "mlp_out", "attn_mask"}
)
VALID_FRAMES = frozenset({"pre_post_norm", "post_norm"})
VALID_POSITION_POLICIES = frozenset({"decision", "all_positions", "prefill_decision"})


@dataclass(frozen=True)
class Site:
    layer: int
    kind: str
    frame: str = "pre_post_norm"
    position_policy: str = "decision"
    indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_SITE_KINDS:
            raise ValueError(f"Unsupported site kind: {self.kind}")
        if self.frame not in VALID_FRAMES:
            raise ValueError(f"Unsupported site frame: {self.frame}")
        if self.position_policy not in VALID_POSITION_POLICIES:
            raise ValueError(f"Unsupported position_policy: {self.position_policy}")

    @property
    def key(self) -> str:
        idx_part = "all" if self.indices is None else ",".join(str(i) for i in self.indices)
        return f"L{self.layer}:{self.kind}:{self.frame}:{self.position_policy}:{idx_part}"


@dataclass(frozen=True)
class ArchitectureSpec:
    model_type: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    o_proj_in_features: int
    has_post_sublayer_norms: bool
    sliding_window: int | None = None


def _get_text_config(model: nn.Module) -> Any:
    cfg = getattr(model, "config", None)
    if cfg is None:
        raise ValueError("Model must expose a .config object")
    if hasattr(cfg, "text_config") and getattr(cfg, "text_config") is not None:
        return cfg.text_config
    return cfg


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise ValueError(f"Cannot locate decoder layers on model class {type(model).__name__}")


def get_o_proj(layer: nn.Module) -> nn.Module:
    return layer.self_attn.o_proj


def get_down_proj(layer: nn.Module) -> nn.Module:
    return layer.mlp.down_proj


def get_self_attn(layer: nn.Module) -> nn.Module:
    return layer.self_attn


def has_true_post_sublayer_norms(model_type: str, layer0: nn.Module) -> bool:
    """Distinguish Gemma2/3 true post-sublayer norms from Qwen/Llama pre-MLP `post_attention_layernorm`."""
    mt = model_type.lower()
    if "gemma2" in mt or "gemma3" in mt:
        return True
    # Structural check: Gemma 2/3 have BOTH pre_feedforward_layernorm and post_feedforward_layernorm
    return hasattr(layer0, "pre_feedforward_layernorm") and hasattr(layer0, "post_feedforward_layernorm")


def get_post_attn_norm(layer: nn.Module, spec: ArchitectureSpec) -> nn.Module | None:
    if not spec.has_post_sublayer_norms:
        return None
    return getattr(layer, "post_attention_layernorm", None)


def get_post_mlp_norm(layer: nn.Module, spec: ArchitectureSpec) -> nn.Module | None:
    if not spec.has_post_sublayer_norms:
        return None
    return getattr(layer, "post_feedforward_layernorm", None)


def inspect_architecture(model: nn.Module) -> ArchitectureSpec:
    cfg = _get_text_config(model)
    layers = get_decoder_layers(model)
    num_layers = int(getattr(cfg, "num_hidden_layers", len(layers)))
    hidden_size = int(cfg.hidden_size)
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    head_dim = int(getattr(cfg, "head_dim", None) or (hidden_size // num_heads))
    intermediate_size = int(cfg.intermediate_size)
    model_type = str(getattr(cfg, "model_type", type(model).__name__))
    sliding_window = getattr(cfg, "sliding_window", None)

    layer0 = layers[0]
    o_proj = get_o_proj(layer0)
    o_in = int(o_proj.in_features)
    expected_o_in = num_heads * head_dim
    if o_in != expected_o_in:
        raise ValueError(
            f"o_proj.in_features ({o_in}) != num_attention_heads ({num_heads}) * head_dim ({head_dim}) = {expected_o_in}"
        )

    down_proj = get_down_proj(layer0)
    if int(down_proj.in_features) != intermediate_size:
        raise ValueError(
            f"down_proj.in_features ({down_proj.in_features}) != intermediate_size ({intermediate_size})"
        )

    post_norms = has_true_post_sublayer_norms(model_type, layer0)
    return ArchitectureSpec(
        model_type=model_type,
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        o_proj_in_features=o_in,
        has_post_sublayer_norms=post_norms,
        sliding_window=int(sliding_window) if sliding_window is not None else None,
    )


def unwrap_hidden(output: Any) -> tuple[torch.Tensor, Callable[[torch.Tensor], Any]]:
    """Handle both raw Tensor and tuple[Tensor, ...] layer outputs across Transformers versions."""
    if isinstance(output, torch.Tensor):
        return output, lambda t: t
    if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        rest = output[1:]
        return output[0], lambda t: (t, *rest)
    raise TypeError(f"Unexpected hook output type: {type(output)}")


def resolve_site_module(
    model: nn.Module,
    spec: ArchitectureSpec,
    site: Site,
) -> tuple[nn.Module, str]:
    """Return (module, hook_point) where hook_point is 'pre' or 'post' or 'pre_kwargs'."""
    layers = get_decoder_layers(model)
    if not (0 <= site.layer < spec.num_layers):
        raise IndexError(f"Layer {site.layer} out of range [0, {spec.num_layers})")
    layer = layers[site.layer]

    if site.kind == "resid_post":
        return layer, "post"
    if site.kind == "attn_head_out":
        return get_o_proj(layer), "pre"
    if site.kind == "attn_out":
        if site.frame == "post_norm" and spec.has_post_sublayer_norms:
            norm = get_post_attn_norm(layer, spec)
            if norm is not None:
                return norm, "post"
        return get_o_proj(layer), "post"
    if site.kind == "mlp_neuron":
        return get_down_proj(layer), "pre"
    if site.kind == "mlp_out":
        if site.frame == "post_norm" and spec.has_post_sublayer_norms:
            norm = get_post_mlp_norm(layer, spec)
            if norm is not None:
                return norm, "post"
        return get_down_proj(layer), "post"
    if site.kind == "attn_mask":
        return get_self_attn(layer), "pre_kwargs"
    raise ValueError(f"Unsupported site kind: {site.kind}")


class HookManager:
    """Context manager guaranteeing hook removal on exit or exception."""

    def __init__(self) -> None:
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def add_forward_hook(self, module: nn.Module, fn: Callable[..., Any]) -> None:
        self._handles.append(module.register_forward_hook(fn))

    def add_forward_pre_hook(
        self,
        module: nn.Module,
        fn: Callable[..., Any],
        with_kwargs: bool = False,
    ) -> None:
        self._handles.append(module.register_forward_pre_hook(fn, with_kwargs=with_kwargs))

    def clear(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "HookManager":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.clear()


def extract_positions(tensor: torch.Tensor, positions: torch.Tensor | None) -> torch.Tensor:
    """Extract [B, ...] at per-batch absolute sequence indices `positions` (shape [B])."""
    if tensor.ndim < 3:
        raise ValueError(f"Expected rank >= 3 tensor [B, T, ...], got shape {tuple(tensor.shape)}")
    if positions is None:
        return tensor
    bsz = tensor.shape[0]
    if positions.shape[0] != bsz:
        raise ValueError(f"positions length {positions.shape[0]} != batch size {bsz}")
    batch_idx = torch.arange(bsz, device=tensor.device)
    return tensor[batch_idx, positions.to(tensor.device)]


def replace_positions(
    tensor: torch.Tensor,
    positions: torch.Tensor | None,
    new_values: torch.Tensor,
) -> torch.Tensor:
    """Out-of-place replacement of selected positions so autograd stays valid."""
    if positions is None:
        if new_values.shape != tensor.shape:
            raise ValueError(f"Shape mismatch: replacement {tuple(new_values.shape)} vs {tuple(tensor.shape)}")
        return new_values.to(dtype=tensor.dtype, device=tensor.device)
    out = tensor.clone()
    bsz = tensor.shape[0]
    batch_idx = torch.arange(bsz, device=tensor.device)
    pos = positions.to(tensor.device)
    if new_values.shape != out[batch_idx, pos].shape:
        raise ValueError(
            f"Position replacement shape mismatch: {tuple(new_values.shape)} vs {tuple(out[batch_idx, pos].shape)}"
        )
    out[batch_idx, pos] = new_values.to(dtype=tensor.dtype, device=tensor.device)
    return out
