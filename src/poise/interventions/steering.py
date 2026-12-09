from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from poise.models.adapter import BatchItem, HookRegistrationFn, ModelAdapter
from poise.models.hooks import (
    ArchitectureSpec,
    HookManager,
    Site,
    extract_positions,
    replace_positions,
    resolve_site_module,
    unwrap_hidden,
)


def make_additive_steering_hook(
    site: Site,
    direction: np.ndarray | torch.Tensor,
    strength: float,
    rms_scale: float = 1.0,
) -> HookRegistrationFn:
    """Subtract `strength * rms_scale * u` from residual activations at `site`."""
    u_vec = torch.as_tensor(direction, dtype=torch.float32).flatten()
    u_norm = float(torch.linalg.norm(u_vec).item())
    if u_norm > 1e-12:
        u_unit = u_vec / u_norm
    else:
        u_unit = torch.zeros_like(u_vec)
    delta_fp32 = -(float(strength) * float(rms_scale)) * u_unit

    def _register(
        hm: HookManager,
        model: nn.Module,
        spec: ArchitectureSpec,
        ctx: dict[str, Any],
    ) -> None:
        mod, point = resolve_site_module(model, spec, site)
        pos = ctx["decision_pos"] if site.position_policy in ("decision", "prefill_decision") else None

        def _apply(x: torch.Tensor) -> torch.Tensor:
            if abs(strength) <= 1e-12 or u_norm <= 1e-12:
                return x
            sel = extract_positions(x, pos)
            d = delta_fp32.to(device=sel.device, dtype=torch.float32)
            if sel.shape[-1] != d.shape[0]:
                raise ValueError(f"Steering direction dim {d.shape[0]} != activation dim {sel.shape[-1]}")
            updated = (sel.to(torch.float32) + d).to(dtype=sel.dtype)
            return replace_positions(x, pos, updated)

        if point == "pre":
            def _pre(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                return (_apply(args[0]), *args[1:])
            hm.add_forward_pre_hook(mod, _pre)
        elif point == "post":
            def _post(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
                t, rewrap = unwrap_hidden(output)
                return rewrap(_apply(t))
            hm.add_forward_hook(mod, _post)

    return _register


def make_subspace_projection_hook(
    site: Site,
    basis_U: np.ndarray | torch.Tensor,
    neutral_mean: np.ndarray | torch.Tensor,
    alpha: float,
) -> HookRegistrationFn:
    """Centered subspace projection: h_new = h - alpha * ((h - m) @ U) @ U.T (FP32 math)."""
    U = torch.as_tensor(basis_U, dtype=torch.float32)
    if U.ndim == 1:
        U = U[:, None]
    m = torch.as_tensor(neutral_mean, dtype=torch.float32).flatten()

    def _register(
        hm: HookManager,
        model: nn.Module,
        spec: ArchitectureSpec,
        ctx: dict[str, Any],
    ) -> None:
        mod, point = resolve_site_module(model, spec, site)
        pos = ctx["decision_pos"] if site.position_policy in ("decision", "prefill_decision") else None

        def _apply(x: torch.Tensor) -> torch.Tensor:
            if abs(alpha) <= 1e-12 or U.shape[1] == 0:
                return x
            sel = extract_positions(x, pos)
            sel32 = sel.to(torch.float32)
            U_dev = U.to(device=sel.device, dtype=torch.float32)
            m_dev = m.to(device=sel.device, dtype=torch.float32)
            if sel32.shape[-1] != U_dev.shape[0]:
                raise ValueError(f"Basis dim {U_dev.shape[0]} != activation dim {sel32.shape[-1]}")
            centered = sel32 - m_dev
            proj = (centered @ U_dev) @ U_dev.T
            updated = (sel32 - float(alpha) * proj).to(dtype=sel.dtype)
            return replace_positions(x, pos, updated)

        if point == "pre":
            def _pre(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                return (_apply(args[0]), *args[1:])
            hm.add_forward_pre_hook(mod, _pre)
        elif point == "post":
            def _post(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
                t, rewrap = unwrap_hidden(output)
                return rewrap(_apply(t))
            hm.add_forward_hook(mod, _post)

    return _register


def make_multilayer_projection_hooks(
    start_layer: int,
    num_layers: int,
    bases_by_layer: dict[int, np.ndarray],
    means_by_layer: dict[int, np.ndarray],
    alpha: float,
    position_policy: str = "all_positions",
) -> list[HookRegistrationFn]:
    """Arditi-style multi-layer directional/subspace ablation from start_layer through final layer."""
    hooks: list[HookRegistrationFn] = []
    for l in range(start_layer, num_layers):
        if l in bases_by_layer and bases_by_layer[l].shape[1] > 0:
            site = Site(layer=l, kind="resid_post", position_policy=position_policy)
            hooks.append(
                make_subspace_projection_hook(site, bases_by_layer[l], means_by_layer[l], alpha=alpha)
            )
    return hooks


def fit_low_rank_das_subspace(
    adapter: ModelAdapter,
    layer: int,
    s_plus: Sequence[BatchItem],
    s_minus: Sequence[BatchItem],
    e_pos: Sequence[BatchItem],
    e_neg: Sequence[BatchItem],
    neutral_mean: np.ndarray,
    rank: int = 4,
    steps: int = 80,
    lr: float = 0.03,
    evidence_weight: float = 2.0,
    seed: int = 0,
) -> np.ndarray:
    """Learn an orthonormal low-rank subspace Q (model weights frozen!) minimizing pressure while preserving evidence."""
    d = adapter.spec.hidden_size
    eff_rank = max(1, min(rank, d))
    site = Site(layer=layer, kind="resid_post")

    with torch.no_grad():
        res_ep = adapter.score(e_pos)
        res_en = adapter.score(e_neg)
    z_ep_base = torch.tensor(
        [r.forced_choice.z for r in res_ep if r.forced_choice is not None],
        dtype=torch.float32,
        device=adapter.device,
    )
    z_en_base = torch.tensor(
        [r.forced_choice.z for r in res_en if r.forced_choice is not None],
        dtype=torch.float32,
        device=adapter.device,
    )
    u_base = z_ep_base - z_en_base

    gen = torch.Generator(device="cpu").manual_seed(seed)
    W = nn.Parameter(torch.randn(d, eff_rank, generator=gen, dtype=torch.float32).to(adapter.device) * 0.1)
    m_dev = torch.as_tensor(neutral_mean, dtype=torch.float32, device=adapter.device).flatten()
    opt = torch.optim.Adam([W], lr=lr)

    n_pairs = min(len(s_plus), len(s_minus), len(e_pos), len(e_neg), 16)
    sp_sub = list(s_plus[:n_pairs])
    sm_sub = list(s_minus[:n_pairs])
    ep_sub = list(e_pos[:n_pairs])
    en_sub = list(e_neg[:n_pairs])
    u_target = u_base[:n_pairs]

    def _diff_z(items: list[BatchItem], Q_mat: torch.Tensor) -> torch.Tensor:
        def _reg(hm: HookManager, model: nn.Module, spec: ArchitectureSpec, ctx: dict[str, Any]) -> None:
            mod, _ = resolve_site_module(model, spec, site)
            pos = ctx["decision_pos"]

            def _post(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
                t, rewrap = unwrap_hidden(output)
                sel = extract_positions(t, pos).to(torch.float32)
                c = sel - m_dev
                upd = (sel - (c @ Q_mat) @ Q_mat.T).to(dtype=t.dtype)
                return rewrap(replace_positions(t, pos, upd))

            hm.add_forward_hook(mod, _post)

        logits, dec_pos = adapter._forward_chunk(items, interventions=[_reg], enable_grad=True)
        zs = []
        for j, it in enumerate(items):
            assert it.token_id_h is not None and it.token_id_not_h is not None
            lv = logits[j, dec_pos[j]].to(torch.float32)
            zs.append(lv[it.token_id_h] - lv[it.token_id_not_h])
        return torch.stack(zs)

    # Gradient accumulation in small microbatches so 7B models fit comfortably in <20 GB VRAM
    micro_bsz = 4
    n_chunks = max(1, (n_pairs + micro_bsz - 1) // micro_bsz)

    for _ in range(steps):
        opt.zero_grad()
        # Separate backward per microbatch and per objective (pressure vs evidence) so only 2 tiny graphs live in VRAM at once
        for c_start in range(0, n_pairs, micro_bsz):
            c_end = min(c_start + micro_bsz, n_pairs)
            weight = float(c_end - c_start) / float(n_pairs)

            Q_s, _ = torch.linalg.qr(W)
            z_sp = _diff_z(sp_sub[c_start:c_end], Q_s)
            z_sm = _diff_z(sm_sub[c_start:c_end], Q_s)
            loss_s = weight * torch.mean((z_sp - z_sm) ** 2)
            loss_s.backward()
            del z_sp, z_sm, loss_s, Q_s

            Q_e, _ = torch.linalg.qr(W)
            z_ep = _diff_z(ep_sub[c_start:c_end], Q_e)
            z_en = _diff_z(en_sub[c_start:c_end], Q_e)
            loss_e = weight * evidence_weight * torch.mean(((z_ep - z_en) - u_target[c_start:c_end]) ** 2)
            loss_e.backward()
            del z_ep, z_en, loss_e, Q_e

        opt.step()

    with torch.no_grad():
        Q_final, _ = torch.linalg.qr(W)
    return Q_final.detach().cpu().numpy().astype(np.float64)
