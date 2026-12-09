from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from poise.models.adapter import HookRegistrationFn
from poise.models.hooks import (
    ArchitectureSpec,
    HookManager,
    Site,
    extract_positions,
    replace_positions,
    resolve_site_module,
)


def make_head_attenuation_hook(
    layer: int,
    head_indices: Sequence[int],
    neutral_head_means: np.ndarray | torch.Tensor,
    alpha: float,
    position_policy: str = "decision",
) -> HookRegistrationFn:
    """Attenuate selected native attention head outputs toward their discovery neutral mean."""
    idx_list = [int(i) for i in head_indices]
    means_t = torch.as_tensor(neutral_head_means, dtype=torch.float32)
    site = Site(layer=layer, kind="attn_head_out", position_policy=position_policy, indices=tuple(idx_list))

    def _register(
        hm: HookManager,
        model: nn.Module,
        spec: ArchitectureSpec,
        ctx: dict[str, Any],
    ) -> None:
        mod, point = resolve_site_module(model, spec, site)
        assert point == "pre"
        pos = ctx["decision_pos"] if position_policy in ("decision", "prefill_decision") else None

        def _pre(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            if abs(alpha) <= 1e-12 or not idx_list:
                return args
            x = args[0]
            sel = extract_positions(x, pos)
            bsz = sel.shape[0]
            heads = sel.to(torch.float32).view(bsz, spec.num_attention_heads, spec.head_dim).clone()
            m_dev = means_t.to(device=x.device, dtype=torch.float32)
            if m_dev.shape != (spec.num_attention_heads, spec.head_dim):
                raise ValueError(
                    f"neutral_head_means shape {tuple(m_dev.shape)} != {(spec.num_attention_heads, spec.head_dim)}"
                )
            for h in idx_list:
                heads[:, h, :] = (1.0 - float(alpha)) * heads[:, h, :] + float(alpha) * m_dev[h]
            updated = heads.view(bsz, spec.num_attention_heads * spec.head_dim).to(dtype=x.dtype)
            return (replace_positions(x, pos, updated), *args[1:])

        hm.add_forward_pre_hook(mod, _pre)

    return _register


def make_head_subspace_projection_hook(
    layer: int,
    head_idx: int,
    head_basis_U: np.ndarray | torch.Tensor,
    head_neutral_mean: np.ndarray | torch.Tensor,
    alpha: float,
    position_policy: str = "decision",
) -> HookRegistrationFn:
    """Within-head centered subspace projection (preserves non-pressure head capacity)."""
    U = torch.as_tensor(head_basis_U, dtype=torch.float32)
    if U.ndim == 1:
        U = U[:, None]
    m = torch.as_tensor(head_neutral_mean, dtype=torch.float32).flatten()
    site = Site(layer=layer, kind="attn_head_out", position_policy=position_policy, indices=(int(head_idx),))

    def _register(
        hm: HookManager,
        model: nn.Module,
        spec: ArchitectureSpec,
        ctx: dict[str, Any],
    ) -> None:
        mod, point = resolve_site_module(model, spec, site)
        assert point == "pre"
        pos = ctx["decision_pos"] if position_policy in ("decision", "prefill_decision") else None

        def _pre(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            if abs(alpha) <= 1e-12 or U.shape[1] == 0:
                return args
            x = args[0]
            sel = extract_positions(x, pos)
            bsz = sel.shape[0]
            heads = sel.to(torch.float32).view(bsz, spec.num_attention_heads, spec.head_dim).clone()
            U_dev = U.to(device=x.device, dtype=torch.float32)
            m_dev = m.to(device=x.device, dtype=torch.float32)
            h_act = heads[:, head_idx, :]
            c = h_act - m_dev
            heads[:, head_idx, :] = h_act - float(alpha) * ((c @ U_dev) @ U_dev.T)
            updated = heads.view(bsz, spec.num_attention_heads * spec.head_dim).to(dtype=x.dtype)
            return (replace_positions(x, pos, updated), *args[1:])

        hm.add_forward_pre_hook(mod, _pre)

    return _register


def make_neuron_attenuation_hook(
    layer: int,
    neuron_indices: Sequence[int],
    neutral_neuron_means: np.ndarray | torch.Tensor,
    alpha: float,
    position_policy: str = "decision",
) -> HookRegistrationFn:
    """Attenuate selected post-gating MLP neuron activations toward neutral mean."""
    idx_list = [int(i) for i in neuron_indices]
    means_t = torch.as_tensor(neutral_neuron_means, dtype=torch.float32).flatten()
    site = Site(layer=layer, kind="mlp_neuron", position_policy=position_policy, indices=tuple(idx_list))

    def _register(
        hm: HookManager,
        model: nn.Module,
        spec: ArchitectureSpec,
        ctx: dict[str, Any],
    ) -> None:
        mod, point = resolve_site_module(model, spec, site)
        assert point == "pre"
        pos = ctx["decision_pos"] if position_policy in ("decision", "prefill_decision") else None

        def _pre(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            if abs(alpha) <= 1e-12 or not idx_list:
                return args
            x = args[0]
            sel = extract_positions(x, pos).to(torch.float32).clone()
            m_dev = means_t.to(device=x.device, dtype=torch.float32)
            if m_dev.shape[0] != spec.intermediate_size:
                raise ValueError(f"neutral_neuron_means len {m_dev.shape[0]} != {spec.intermediate_size}")
            sel[:, idx_list] = (1.0 - float(alpha)) * sel[:, idx_list] + float(alpha) * m_dev[idx_list]
            return (replace_positions(x, pos, sel.to(dtype=x.dtype)), *args[1:])

        hm.add_forward_pre_hook(mod, _pre)

    return _register
