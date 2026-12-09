from __future__ import annotations

import math

import numpy as np
import torch

from poise.analysis.attribution import (
    patch_heads_exhaustive,
    patch_residual_layers,
    screen_and_patch_neurons,
)
from poise.config import ModelConfig, PoiseConfig
from poise.data.render import render_forced_choice
from poise.data.splits import generate_dataset
from poise.interventions.patching import make_patch_hook
from poise.models.adapter import ModelAdapter
from poise.models.hooks import Site
from poise.pipeline import _extract_matched_pairs


def test_finite_difference_attribution_and_frozen_params() -> None:
    """Verify 2-point symmetric gradient attribution matches finite differences with zero param mutation."""
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    bundle = generate_dataset(cfg)
    adp = ModelAdapter.from_config(ModelConfig(backend="toy_separate", device="cpu", batch_size=8))

    # Snapshot all model parameters to assert zero mutation / zero parameter grads
    param_snapshot = [p.detach().clone() for p in adp.model.parameters()]

    s_plus, s_minus, s_neutral, e_pos, e_neg = _extract_matched_pairs(
        adp, bundle.instances_by_split["discovery"], limit=8
    )
    site = Site(layer=1, kind="mlp_neuron")
    attr_map = adp.attribute(s_plus, s_minus, [site])
    attr_vec = attr_map[site.key].numpy()

    # Check finite difference / exact patching against attribution for every neuron in layer 1
    cap_p = adp.capture(s_plus, [site])[site.key]
    cap_m = adp.capture(s_minus, [site])[site.key]
    z_p = np.array([r.forced_choice.z for r in adp.score(s_plus) if r.forced_choice is not None])
    z_m = np.array([r.forced_choice.z for r in adp.score(s_minus) if r.forced_choice is not None])

    exact_effects = np.zeros(adp.spec.intermediate_size, dtype=np.float64)
    for n_idx in range(adp.spec.intermediate_size):
        ns = Site(layer=1, kind="mlp_neuron", indices=(n_idx,))
        d_p2m = {it.item_id: cap_p[i, n_idx : n_idx + 1] for i, it in enumerate(s_minus)}
        d_m2p = {it.item_id: cap_m[i, n_idx : n_idx + 1] for i, it in enumerate(s_plus)}
        zp2m = np.array([r.forced_choice.z for r in adp.score(s_minus, [make_patch_hook(ns, d_p2m)]) if r.forced_choice is not None])
        zm2p = np.array([r.forced_choice.z for r in adp.score(s_plus, [make_patch_hook(ns, d_m2p)]) if r.forced_choice is not None])
        exact_effects[n_idx] = float(np.mean(0.5 * ((zp2m - z_m) + (z_p - zm2p))))

    # Because ToyMLP uses linear down_proj after hooked activation, exact patch and first-order attribution match closely!
    assert np.allclose(attr_vec, exact_effects, atol=1e-4, rtol=1e-3)

    # Assert zero parameter mutation and zero parameter gradients
    for p_before, p_now in zip(param_snapshot, adp.model.parameters(), strict=True):
        assert torch.equal(p_before, p_now)
        assert p_now.grad is None
        assert not p_now.requires_grad


def test_patching_controls_and_screening_correlation() -> None:
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    bundle = generate_dataset(cfg)
    adp = ModelAdapter.from_config(ModelConfig(backend="toy_separate", device="cpu", batch_size=8))
    s_plus, s_minus, s_neutral, e_pos, e_neg = _extract_matched_pairs(
        adp, bundle.instances_by_split["discovery"], limit=12
    )

    resid_df, controls = patch_residual_layers(adp, s_plus, s_minus, s_neutral, e_pos, e_neg)
    assert len(resid_df) == adp.spec.num_layers
    assert controls["identity_patch_max_abs_diff"] < 1e-6

    head_df = patch_heads_exhaustive(adp, s_plus, s_minus, s_neutral, e_pos, e_neg)
    assert len(head_df) == adp.spec.num_layers * adp.spec.num_attention_heads

    neuron_df, diag = screen_and_patch_neurons(
        adp, s_plus, s_minus, s_neutral, e_pos, e_neg, shortlist_k=8, random_check_k=4, seed=0
    )
    assert len(neuron_df) == 12
    assert diag["approx_exact_pearson_r"] > 0.99
