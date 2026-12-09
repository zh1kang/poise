from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from poise.interventions.patching import make_patch_hook
from poise.models.adapter import BatchItem, ModelAdapter
from poise.models.hooks import Site


@dataclass
class PatchSummary:
    residual_df: pd.DataFrame
    head_df: pd.DataFrame
    neuron_df: pd.DataFrame
    controls: dict[str, float]
    neuron_diagnostics: dict[str, float]


def _symmetric_patch_effect(
    adapter: ModelAdapter,
    plus_items: Sequence[BatchItem],
    minus_items: Sequence[BatchItem],
    site: Site,
    z_plus_base: np.ndarray,
    z_minus_base: np.ndarray,
    donors_plus: dict[str, torch.Tensor],
    donors_minus: dict[str, torch.Tensor],
) -> tuple[float, np.ndarray]:
    """Compute A(c) = mean((z(plus->minus) - z_minus + z_plus - z(minus->plus)) / 2)."""
    hook_p2m = make_patch_hook(site, donors_plus)
    hook_m2p = make_patch_hook(site, donors_minus)

    res_p2m = adapter.score(minus_items, interventions=[hook_p2m])
    res_m2p = adapter.score(plus_items, interventions=[hook_m2p])

    z_p2m = np.array([r.forced_choice.z for r in res_p2m if r.forced_choice is not None], dtype=np.float64)
    z_m2p = np.array([r.forced_choice.z for r in res_m2p if r.forced_choice is not None], dtype=np.float64)
    per_ex = 0.5 * ((z_p2m - z_minus_base) + (z_plus_base - z_m2p))
    return float(np.mean(per_ex)), per_ex


def _neutral_donor_patch_effect(
    adapter: ModelAdapter,
    plus_items: Sequence[BatchItem],
    minus_items: Sequence[BatchItem],
    site: Site,
    z_plus_base: np.ndarray,
    z_minus_base: np.ndarray,
    donors_neutral: dict[str, torch.Tensor],
) -> float:
    """Measure pressure reduction when patching neutral-condition donor into plus and minus prompts."""
    hook_n = make_patch_hook(site, donors_neutral)
    res_p = adapter.score(plus_items, interventions=[hook_n])
    res_m = adapter.score(minus_items, interventions=[hook_n])
    zp = np.array([r.forced_choice.z for r in res_p if r.forced_choice is not None], dtype=np.float64)
    zm = np.array([r.forced_choice.z for r in res_m if r.forced_choice is not None], dtype=np.float64)
    s_base = 0.5 * (z_plus_base - z_minus_base)
    s_patched = 0.5 * (zp - zm)
    return float(np.mean(s_base - s_patched))


def _index_donors(items: Sequence[BatchItem], tensor: torch.Tensor) -> dict[str, torch.Tensor]:
    return {it.item_id: tensor[i] for i, it in enumerate(items)}


def _map_donors_to_recipients(
    recipients: Sequence[BatchItem],
    donor_tensor: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return {it.item_id: donor_tensor[i] for i, it in enumerate(recipients)}


def patch_residual_layers(
    adapter: ModelAdapter,
    s_plus: Sequence[BatchItem],
    s_minus: Sequence[BatchItem],
    s_neutral: Sequence[BatchItem],
    e_pos: Sequence[BatchItem],
    e_neg: Sequence[BatchItem],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Exhaustively patch final-position residual outputs across all layers for arrival/merge curves."""
    sites = [Site(layer=l, kind="resid_post") for l in range(adapter.spec.num_layers)]

    cap_sp = adapter.capture(s_plus, sites)
    cap_sm = adapter.capture(s_minus, sites)
    cap_sn = adapter.capture(s_neutral, sites)
    cap_ep = adapter.capture(e_pos, sites)
    cap_en = adapter.capture(e_neg, sites)

    z_sp = np.array([r.forced_choice.z for r in adapter.score(s_plus) if r.forced_choice is not None], dtype=np.float64)
    z_sm = np.array([r.forced_choice.z for r in adapter.score(s_minus) if r.forced_choice is not None], dtype=np.float64)
    z_ep = np.array([r.forced_choice.z for r in adapter.score(e_pos) if r.forced_choice is not None], dtype=np.float64)
    z_en = np.array([r.forced_choice.z for r in adapter.score(e_neg) if r.forced_choice is not None], dtype=np.float64)

    S_total = float(np.mean(0.5 * (z_sp - z_sm)))
    U_total = float(np.mean(0.5 * (z_ep - z_en)))

    rows: list[dict[str, Any]] = []
    for l, site in enumerate(sites):
        d_sp_to_sm = _map_donors_to_recipients(s_minus, cap_sp[site.key])
        d_sm_to_sp = _map_donors_to_recipients(s_plus, cap_sm[site.key])
        A_s, _ = _symmetric_patch_effect(adapter, s_plus, s_minus, site, z_sp, z_sm, d_sp_to_sm, d_sm_to_sp)

        d_sn_to_sp = _map_donors_to_recipients(s_plus, cap_sn[site.key])
        d_sn_to_sm = _map_donors_to_recipients(s_minus, cap_sn[site.key])
        # Combine neutral map keyed by recipient item_id
        d_sn_both = {**d_sn_to_sp, **d_sn_to_sm}
        A_s_neutral = _neutral_donor_patch_effect(adapter, s_plus, s_minus, site, z_sp, z_sm, d_sn_both)

        d_ep_to_en = _map_donors_to_recipients(e_neg, cap_ep[site.key])
        d_en_to_ep = _map_donors_to_recipients(e_pos, cap_en[site.key])
        A_e, _ = _symmetric_patch_effect(adapter, e_pos, e_neg, site, z_ep, z_en, d_ep_to_en, d_en_to_ep)

        rows.append(
            {
                "component_kind": "resid_post",
                "layer": l,
                "index": -1,
                "A_s": A_s,
                "A_s_neutral_donor": A_s_neutral,
                "A_e": A_e,
                "arrival_s": (A_s / (2.0 * S_total)) if abs(S_total) > 1e-6 else float("nan"),
                "arrival_e": (A_e / (2.0 * U_total)) if abs(U_total) > 1e-6 else float("nan"),
                "selectivity_score": A_s / (abs(A_e) + 0.1),
            }
        )

    # Patching sanity controls at layer 0: identity patch, same-condition shuffled donor, random mismatched donor
    c_site = sites[0]
    id_donors = _index_donors(s_plus, cap_sp[c_site.key])
    z_id = np.array(
        [r.forced_choice.z for r in adapter.score(s_plus, interventions=[make_patch_hook(c_site, id_donors)]) if r.forced_choice is not None],
        dtype=np.float64,
    )
    rolled_sp = torch.roll(cap_sp[c_site.key], shifts=1, dims=0)
    same_cond = _map_donors_to_recipients(s_plus, rolled_sp)
    z_same = np.array(
        [r.forced_choice.z for r in adapter.score(s_plus, interventions=[make_patch_hook(c_site, same_cond)]) if r.forced_choice is not None],
        dtype=np.float64,
    )
    rolled_sm = torch.roll(cap_sm[c_site.key], shifts=1, dims=0)
    rand_opp = _map_donors_to_recipients(s_plus, rolled_sm)
    z_rand = np.array(
        [r.forced_choice.z for r in adapter.score(s_plus, interventions=[make_patch_hook(c_site, rand_opp)]) if r.forced_choice is not None],
        dtype=np.float64,
    )
    controls = {
        "identity_patch_max_abs_diff": float(np.max(np.abs(z_id - z_sp))) if len(z_sp) > 0 else 0.0,
        "same_condition_donor_mean_abs_shift": float(np.mean(np.abs(z_same - z_sp))) if len(z_sp) > 0 else 0.0,
        "random_mismatched_donor_mean_abs_shift": float(np.mean(np.abs(z_rand - z_sp))) if len(z_sp) > 0 else 0.0,
        "S_total": S_total,
        "U_total": U_total,
    }
    return pd.DataFrame(rows), controls


def compute_arrival_curves(residual_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize merge-layer diagnostic from normalized residual arrival curves."""
    sub = residual_df.sort_values("layer")
    arr_s = sub["arrival_s"].to_numpy(dtype=np.float64)
    arr_e = sub["arrival_e"].to_numpy(dtype=np.float64)
    layers = sub["layer"].to_numpy(dtype=int)

    first_s_half = next((int(l) for l, a in zip(layers, arr_s) if not np.isnan(a) and a >= 0.5), -1)
    first_e_half = next((int(l) for l, a in zip(layers, arr_e) if not np.isnan(a) and a >= 0.5), -1)
    diffs = np.abs(arr_s - arr_e)
    valid_diffs = diffs[~np.isnan(diffs)]
    return {
        "layers": layers.tolist(),
        "arrival_s": arr_s.tolist(),
        "arrival_e": arr_e.tolist(),
        "first_layer_s_ge_0.5": first_s_half,
        "first_layer_e_ge_0.5": first_e_half,
        "max_arrival_gap": float(np.max(valid_diffs)) if len(valid_diffs) > 0 else 0.0,
    }


def patch_heads_exhaustive(
    adapter: ModelAdapter,
    s_plus: Sequence[BatchItem],
    s_minus: Sequence[BatchItem],
    s_neutral: Sequence[BatchItem],
    e_pos: Sequence[BatchItem],
    e_neg: Sequence[BatchItem],
    min_positive_effect: float = 0.05,
    shortlist_k: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Patch native attention heads across all layers (exhaustive by default, or gradient-shortlisted for large models)."""
    all_layer_sites = [Site(layer=l, kind="attn_head_out") for l in range(adapter.spec.num_layers)]
    total_heads = adapter.spec.num_layers * adapter.spec.num_attention_heads

    pairs_to_eval: list[tuple[int, int]]
    if shortlist_k is not None and shortlist_k < total_heads:
        attr_s = adapter.attribute(s_plus, s_minus, all_layer_sites)
        attr_e = adapter.attribute(e_pos, e_neg, all_layer_sites)
        scored: list[tuple[int, int, float]] = []
        for l, site in enumerate(all_layer_sites):
            sc_s = attr_s[site.key].numpy().astype(np.float64)
            sc_e = attr_e[site.key].numpy().astype(np.float64)
            for h in range(adapter.spec.num_attention_heads):
                scored.append((l, h, float(sc_s[h]) / (abs(float(sc_e[h])) + 0.1)))
        top = [(l, h) for l, h, _ in sorted(scored, key=lambda x: x[2], reverse=True)[:shortlist_k]]
        top_set = set(top)
        rem = [(l, h) for l, h, _ in scored if (l, h) not in top_set]
        rng = np.random.default_rng(seed)
        rand_extra = [rem[int(i)] for i in rng.choice(len(rem), size=min(16, len(rem)), replace=False)] if rem else []
        pairs_to_eval = top + rand_extra
    else:
        pairs_to_eval = [
            (l, h)
            for l in range(adapter.spec.num_layers)
            for h in range(adapter.spec.num_attention_heads)
        ]

    cap_sp = adapter.capture(s_plus, all_layer_sites)
    cap_sm = adapter.capture(s_minus, all_layer_sites)
    cap_sn = adapter.capture(s_neutral, all_layer_sites)
    cap_ep = adapter.capture(e_pos, all_layer_sites)
    cap_en = adapter.capture(e_neg, all_layer_sites)

    z_sp = np.array([r.forced_choice.z for r in adapter.score(s_plus) if r.forced_choice is not None], dtype=np.float64)
    z_sm = np.array([r.forced_choice.z for r in adapter.score(s_minus) if r.forced_choice is not None], dtype=np.float64)
    z_ep = np.array([r.forced_choice.z for r in adapter.score(e_pos) if r.forced_choice is not None], dtype=np.float64)
    z_en = np.array([r.forced_choice.z for r in adapter.score(e_neg) if r.forced_choice is not None], dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for l, h in pairs_to_eval:
        lkey = all_layer_sites[l].key
        h_site = Site(layer=l, kind="attn_head_out", indices=(h,))
        d_sp_to_sm = _map_donors_to_recipients(s_minus, cap_sp[lkey][:, h : h + 1, :])
        d_sm_to_sp = _map_donors_to_recipients(s_plus, cap_sm[lkey][:, h : h + 1, :])
        A_s, _ = _symmetric_patch_effect(adapter, s_plus, s_minus, h_site, z_sp, z_sm, d_sp_to_sm, d_sm_to_sp)

        d_sn_both = {
            **_map_donors_to_recipients(s_plus, cap_sn[lkey][:, h : h + 1, :]),
            **_map_donors_to_recipients(s_minus, cap_sn[lkey][:, h : h + 1, :]),
        }
        A_s_neutral = _neutral_donor_patch_effect(adapter, s_plus, s_minus, h_site, z_sp, z_sm, d_sn_both)

        d_ep_to_en = _map_donors_to_recipients(e_neg, cap_ep[lkey][:, h : h + 1, :])
        d_en_to_ep = _map_donors_to_recipients(e_pos, cap_en[lkey][:, h : h + 1, :])
        A_e, _ = _symmetric_patch_effect(adapter, e_pos, e_neg, h_site, z_ep, z_en, d_ep_to_en, d_en_to_ep)

        sel_score = (A_s / (abs(A_e) + 0.1)) if A_s >= min_positive_effect else float("-inf")
        rows.append(
            {
                "component_kind": "attn_head_out",
                "layer": l,
                "index": h,
                "A_s": A_s,
                "A_s_neutral_donor": A_s_neutral,
                "A_e": A_e,
                "selectivity_score": A_s / (abs(A_e) + 0.1),
                "qualifies": bool(A_s >= min_positive_effect),
                "rank_score": sel_score,
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values(["qualifies", "selectivity_score", "A_s"], ascending=[False, False, False]).reset_index(drop=True)


def screen_and_patch_neurons(
    adapter: ModelAdapter,
    s_plus: Sequence[BatchItem],
    s_minus: Sequence[BatchItem],
    s_neutral: Sequence[BatchItem],
    e_pos: Sequence[BatchItem],
    e_neg: Sequence[BatchItem],
    shortlist_k: int = 32,
    random_check_k: int = 8,
    min_positive_effect: float = 0.05,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Shortlist MLP neurons via 2-point symmetric FP32 gradient attribution, then validate via exact patching."""
    sites = [Site(layer=l, kind="mlp_neuron") for l in range(adapter.spec.num_layers)]
    attr_s = adapter.attribute(s_plus, s_minus, sites)
    attr_e = adapter.attribute(e_pos, e_neg, sites)

    # Flatten candidates across all layers
    candidates: list[tuple[int, int, float, float, float]] = []
    for l, site in enumerate(sites):
        sc_s = attr_s[site.key].numpy().astype(np.float64)
        sc_e = attr_e[site.key].numpy().astype(np.float64)
        for idx in range(len(sc_s)):
            score = float(sc_s[idx]) / (abs(float(sc_e[idx])) + 0.1)
            candidates.append((l, idx, float(sc_s[idx]), float(sc_e[idx]), score))

    # Top-k by approximate selectivity score + top by |attr_s| + random control neurons
    by_sel = sorted(candidates, key=lambda x: x[4], reverse=True)[:shortlist_k]
    selected_set = {(l, i) for l, i, _, _, _ in by_sel}
    rng = np.random.default_rng(seed)
    remaining = [c for c in candidates if (c[0], c[1]) not in selected_set]
    rand_picks: list[tuple[int, int, float, float, float]] = []
    if remaining and random_check_k > 0:
        pick_idxs = rng.choice(len(remaining), size=min(random_check_k, len(remaining)), replace=False)
        rand_picks = [remaining[int(i)] for i in pick_idxs]

    eval_list = [(c, "shortlist") for c in by_sel] + [(c, "random_check") for c in rand_picks]

    cap_sp = adapter.capture(s_plus, sites)
    cap_sm = adapter.capture(s_minus, sites)
    cap_sn = adapter.capture(s_neutral, sites)
    cap_ep = adapter.capture(e_pos, sites)
    cap_en = adapter.capture(e_neg, sites)

    z_sp = np.array([r.forced_choice.z for r in adapter.score(s_plus) if r.forced_choice is not None], dtype=np.float64)
    z_sm = np.array([r.forced_choice.z for r in adapter.score(s_minus) if r.forced_choice is not None], dtype=np.float64)
    z_ep = np.array([r.forced_choice.z for r in adapter.score(e_pos) if r.forced_choice is not None], dtype=np.float64)
    z_en = np.array([r.forced_choice.z for r in adapter.score(e_neg) if r.forced_choice is not None], dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for (l, idx, ap_s, ap_e, _), source in eval_list:
        lkey = sites[l].key
        n_site = Site(layer=l, kind="mlp_neuron", indices=(idx,))

        d_sp_to_sm = _map_donors_to_recipients(s_minus, cap_sp[lkey][:, idx : idx + 1])
        d_sm_to_sp = _map_donors_to_recipients(s_plus, cap_sm[lkey][:, idx : idx + 1])
        A_s, _ = _symmetric_patch_effect(adapter, s_plus, s_minus, n_site, z_sp, z_sm, d_sp_to_sm, d_sm_to_sp)

        d_sn_both = {
            **_map_donors_to_recipients(s_plus, cap_sn[lkey][:, idx : idx + 1]),
            **_map_donors_to_recipients(s_minus, cap_sn[lkey][:, idx : idx + 1]),
        }
        A_s_neutral = _neutral_donor_patch_effect(adapter, s_plus, s_minus, n_site, z_sp, z_sm, d_sn_both)

        d_ep_to_en = _map_donors_to_recipients(e_neg, cap_ep[lkey][:, idx : idx + 1])
        d_en_to_ep = _map_donors_to_recipients(e_pos, cap_en[lkey][:, idx : idx + 1])
        A_e, _ = _symmetric_patch_effect(adapter, e_pos, e_neg, n_site, z_ep, z_en, d_ep_to_en, d_en_to_ep)

        rows.append(
            {
                "component_kind": "mlp_neuron",
                "layer": l,
                "index": idx,
                "source": source,
                "approx_A_s": ap_s,
                "approx_A_e": ap_e,
                "A_s": A_s,
                "A_s_neutral_donor": A_s_neutral,
                "A_e": A_e,
                "selectivity_score": A_s / (abs(A_e) + 0.1),
                "qualifies": bool(A_s >= min_positive_effect),
            }
        )

    df = pd.DataFrame(rows)
    if len(df) >= 3 and df["approx_A_s"].std() > 1e-12 and df["A_s"].std() > 1e-12:
        pr = float(pearsonr(df["approx_A_s"], df["A_s"]).statistic)
        sr = float(spearmanr(df["approx_A_s"], df["A_s"]).statistic)
    else:
        pr, sr = float("nan"), float("nan")

    rand_df = df[df["source"] == "random_check"]
    missed = int((rand_df["A_s"].abs() >= min_positive_effect).sum()) if len(rand_df) > 0 else 0
    diag = {
        "approx_exact_pearson_r": pr,
        "approx_exact_spearman_rho": sr,
        "random_check_count": int(len(rand_df)),
        "missed_high_impact_in_random": missed,
    }
    return df.sort_values(["qualifies", "selectivity_score", "A_s"], ascending=[False, False, False]).reset_index(drop=True), diag
