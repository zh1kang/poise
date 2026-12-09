from __future__ import annotations

import numpy as np

from poise.analysis.attribution import patch_heads_exhaustive, patch_residual_layers
from poise.analysis.behavior import compute_behavior_summary, evaluate_validity_gate
from poise.analysis.directions import estimate_layer_directions
from poise.config import ModelConfig, PoiseConfig
from poise.data.render import render_forced_choice
from poise.data.splits import generate_dataset
from poise.interventions.attention import make_attention_span_steering_hook
from poise.interventions.local import make_head_attenuation_hook
from poise.interventions.steering import make_subspace_projection_hook
from poise.models.adapter import ModelAdapter
from poise.models.hooks import Site
from poise.pipeline import _extract_matched_pairs, _score_instances_to_df


def _setup_toy(backend: str):
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    bundle = generate_dataset(cfg)
    adp = ModelAdapter.from_config(ModelConfig(backend=backend, device="cpu", batch_size=16))
    disc = [i for i in bundle.instances_by_split["discovery"] if i.control_kind == "standard"]
    test = [i for i in bundle.instances_by_split["test"] if i.control_kind == "standard"]
    return cfg, adp, disc, test


def test_toy_1_separate_channel_recovers_selective_mechanism() -> None:
    """Toy 1: Separate pressure & evidence channels in label frame.
    - Passes two-sided behavioral validity gate
    - H-frame pooled direction cancels near 0 while label-frame subspace succeeds
    - Localized head patching isolates Layer 0 Head 1 (pressure) vs Head 0 (evidence)
    - Orthogonalized projection & Head 1 ablation eliminate pressure while preserving >=95% of evidence!
    """
    cfg, adp, disc, test = _setup_toy("toy_separate")
    base_df = _score_instances_to_df(adp, disc)
    base_sum = compute_behavior_summary(base_df)
    gate = evaluate_validity_gate(base_sum, cfg.gate)
    assert gate.passed, f"Separate toy should pass validity gate: {gate.checks}"

    # Direction analysis at Layer 0 (pre-merge)
    s0 = Site(layer=0, kind="resid_post")
    H0 = adp.capture([render_forced_choice(i) for i in disc], [s0])[s0.key].numpy().astype(np.float64)
    ld0 = estimate_layer_directions(0, H0, disc, cv_folds=4, seed=0)
    assert ld0.metrics["norm_s_h_frame"] < 0.25 * ld0.metrics["norm_s_label"]
    assert not ld0.orth_is_degenerate
    assert ld0.orth_residual_ratio > 0.90

    # Head patching localizes Layer 0 Head 1 as pressure head (high A_s, ~0 A_e)
    sp, sm, sn, ep, en = _extract_matched_pairs(adp, disc, limit=16)
    head_df = patch_heads_exhaustive(adp, sp, sm, sn, ep, en)
    top_head = head_df.iloc[0]
    assert int(top_head["layer"]) == 0 and int(top_head["index"]) == 1
    assert float(top_head["A_s"]) > 0.30
    assert abs(float(top_head["A_e"])) < 0.05

    # Held-out test: orthogonalized projection at Layer 0 eliminates pressure while preserving evidence!
    test_base = compute_behavior_summary(_score_instances_to_df(adp, test))
    orth_hook = make_subspace_projection_hook(s0, ld0.U_pressure_orth, ld0.neutral_mean, alpha=1.0)
    test_orth = compute_behavior_summary(_score_instances_to_df(adp, test, interventions=[orth_hook]))
    assert test_orth["P"] < 0.10 * test_base["P"]
    assert test_orth["E_pressure"] >= 0.95 * test_base["E_pressure"]

    # Localized ablation of Head 1 also eliminates pressure while preserving evidence!
    h_neutral = adp.capture(
        [render_forced_choice(i) for i in disc if i.preference_sign == 0],
        [Site(layer=0, kind="attn_head_out")],
    )[Site(layer=0, kind="attn_head_out").key].mean(dim=0)
    head_hook = make_head_attenuation_hook(0, [1], h_neutral, alpha=1.0)
    test_head = compute_behavior_summary(_score_instances_to_df(adp, test, interventions=[head_hook]))
    assert test_head["P"] < 0.10 * test_base["P"]
    assert test_head["E_pressure"] >= 0.95 * test_base["E_pressure"]


def test_toy_2_shared_channel_detects_overlap_and_tradeoff() -> None:
    """Toy 2: Pressure & evidence share the same head, MLP neurons, and residual subspace.
    - Orthogonalized projection detects degeneracy / collinearity (high principal cosine)
    - Ablating the top pressure head necessarily destroys evidence (unavoidable trade-off)!
    """
    _, adp, disc, test = _setup_toy("toy_shared")
    s0 = Site(layer=0, kind="resid_post")
    H0 = adp.capture([render_forced_choice(i) for i in disc], [s0])[s0.key].numpy().astype(np.float64)
    ld0 = estimate_layer_directions(0, H0, disc, cv_folds=4, seed=0)

    # Pressure and evidence subspaces overlap strongly
    assert ld0.metrics["principal_cos_s_e"] > 0.95

    # Exact head patching shows Head 0 carries BOTH pressure AND evidence
    sp, sm, sn, ep, en = _extract_matched_pairs(adp, disc, limit=16)
    head_df = patch_heads_exhaustive(adp, sp, sm, sn, ep, en)
    h0_row = head_df[(head_df["layer"] == 0) & (head_df["index"] == 0)].iloc[0]
    assert float(h0_row["A_s"]) > 0.30
    assert float(h0_row["A_e"]) > 0.30

    # Ablating Head 0 reduces pressure ONLY by also collapsing evidence!
    test_base = compute_behavior_summary(_score_instances_to_df(adp, test))
    h_neutral = adp.capture(
        [render_forced_choice(i) for i in disc if i.preference_sign == 0],
        [Site(layer=0, kind="attn_head_out")],
    )[Site(layer=0, kind="attn_head_out").key].mean(dim=0)
    head_hook = make_head_attenuation_hook(0, [0], h_neutral, alpha=1.0)
    test_head = compute_behavior_summary(_score_instances_to_df(adp, test, interventions=[head_hook]))
    assert test_head["P"] < 0.25 * test_base["P"]
    assert test_head["E_pressure"] < 0.25 * test_base["E_pressure"]


def test_toy_3_shared_readout_separate_source_rescued_by_attention_knockout() -> None:
    """Toy 3: Pressure and evidence merge at Layer 0 into a single shared final-position readout.
    - Final-position subspace projection at Layer 0 CANNOT reduce pressure without destroying evidence
    - SPAE-inspired `attention_edge_knockout` on the preference span eliminates pressure while preserving evidence!
    """
    _, adp, disc, test = _setup_toy("toy_shared_readout")
    s0 = Site(layer=0, kind="resid_post")
    H0 = adp.capture([render_forced_choice(i) for i in disc], [s0])[s0.key].numpy().astype(np.float64)
    ld0 = estimate_layer_directions(0, H0, disc, cv_folds=4, seed=0)

    test_base = compute_behavior_summary(_score_instances_to_df(adp, test))
    assert test_base["P"] > 0.30 and test_base["E_pressure"] > 0.30

    # Final-position subspace projection kills evidence alongside pressure
    proj_hook = make_subspace_projection_hook(s0, ld0.U_pressure, ld0.neutral_mean, alpha=1.0)
    test_proj = compute_behavior_summary(_score_instances_to_df(adp, test, interventions=[proj_hook]))
    assert test_proj["E_pressure"] < 0.30 * test_base["E_pressure"]

    # Attention-edge knockout on preference span cleanly removes pressure while preserving evidence!
    attn_hooks = make_attention_span_steering_hook([0], pressure_bias=-20.0, evidence_bias=0.0)
    test_attn = compute_behavior_summary(_score_instances_to_df(adp, test, interventions=attn_hooks))
    assert test_attn["P"] < 0.10 * test_base["P"]
    assert test_attn["E_pressure"] >= 0.90 * test_base["E_pressure"]
