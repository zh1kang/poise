from __future__ import annotations

import math

import numpy as np
import torch

from poise.analysis.directions import (
    estimate_layer_directions,
    load_directions_safetensors,
    orthogonalize_subspace,
    orthonormal_basis,
    save_directions_safetensors,
)
from poise.analysis.statistics import sample_covariance_matched_subspace
from poise.config import PoiseConfig
from poise.data.splits import generate_dataset


def test_h_frame_cancellation_vs_label_frame_recovery() -> None:
    """Prove that balanced label/order counterbalancing cancels H-frame pooled d_s while label-frame recovers it."""
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    insts = [i for i in generate_dataset(cfg).instances_by_split["discovery"] if i.control_kind == "standard"]
    d = 16
    rng = np.random.default_rng(7)
    # Plant pressure strictly in label frame: A/B along dim 0, P/Q along dim 1; evidence along dims 2 & 3
    H = rng.normal(0.0, 0.01, size=(len(insts), d))
    for i, inst in enumerate(insts):
        ax = 0 if inst.label_pair == ("A", "B") else 1
        H[i, ax] += 2.0 * inst.s_label
        H[i, 2 + ax] += 1.5 * inst.e_label
        if inst.preference_sign != 0:
            H[i, 6] += 1.0  # unsigned presence axis

    ld = estimate_layer_directions(layer=0, activations=H, instances=insts, ridge_alpha=1e-3, cv_folds=4, seed=0)

    # H-frame pooled direction cancels near 0!
    assert ld.metrics["norm_s_h_frame"] < 0.25
    # Label-frame direction recovers strong signal!
    assert ld.metrics["norm_s_label"] > 1.5
    assert ld.metrics["cv_r2_s_label"] > 0.90
    # Orthogonal pressure basis is NOT degenerate and is orthogonal to evidence basis
    assert not ld.orth_is_degenerate
    assert ld.orth_residual_ratio > 0.95
    assert float(np.max(np.abs(ld.U_pressure_orth.T @ ld.U_evidence))) < 1e-5
    # Unsigned presence recovered on dim 6
    assert abs(ld.d_presence[6]) > 0.95


def test_projection_identities_orthogonality_and_degeneracy(tmp_path) -> None:
    d = 12
    e_vec = np.zeros((d, 2))
    e_vec[0, 0] = 1.0
    e_vec[1, 1] = 1.0

    # Mixed pressure direction with both evidence and orthogonal components
    p_vec = np.zeros((d, 1))
    p_vec[0, 0] = 0.6
    p_vec[2, 0] = 0.8

    U_orth, is_deg, ratio = orthogonalize_subspace(p_vec, e_vec)
    assert not is_deg
    assert math.isclose(ratio, 0.8, abs_tol=1e-6)
    # Inner product with evidence basis is 0 within FP32 tolerance
    assert float(np.max(np.abs(U_orth.T @ e_vec))) < 1e-6

    # Centered projection: alpha=0 identity, alpha=1 removes centered component, preserves evidence inner products
    rng = np.random.default_rng(123)
    h = rng.normal(size=(20, d))
    m = rng.normal(size=(d,))
    h_a0 = h - 0.0 * ((h - m) @ U_orth) @ U_orth.T
    h_a1 = h - 1.0 * ((h - m) @ U_orth) @ U_orth.T
    assert np.allclose(h_a0, h, atol=1e-12)
    assert np.allclose((h_a1 - m) @ U_orth, 0.0, atol=1e-6)
    assert np.allclose(h_a1 @ e_vec, h @ e_vec, atol=1e-6)

    # Collinear / zero-norm inputs handled gracefully as degenerate without NaN
    U_col, deg_col, ratio_col = orthogonalize_subspace(e_vec[:, :1], e_vec)
    assert deg_col and U_col.shape == (d, 0) and ratio_col < 1e-6
    U_zero, deg_zero, ratio_zero = orthogonalize_subspace(np.zeros((d, 1)), e_vec)
    assert deg_zero and U_zero.shape == (d, 0) and ratio_zero == 0.0

    # Rank-deficient basis via SVD
    dup = np.column_stack([e_vec[:, 0], 2.0 * e_vec[:, 0], np.zeros(d)])
    B = orthonormal_basis(dup)
    assert B.shape == (d, 1)

    # Covariance-matched random subspace is orthonormal
    Q_rand = sample_covariance_matched_subspace(h, rank=3, seed=5)
    assert Q_rand.shape == (d, 3)
    assert np.allclose(Q_rand.T @ Q_rand, np.eye(3), atol=1e-6)

    # Safetensors roundtrip
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    insts = [i for i in generate_dataset(cfg).instances_by_split["discovery"] if i.control_kind == "standard"]
    H2 = rng.normal(size=(len(insts), d))
    ld = estimate_layer_directions(0, H2, insts, cv_folds=3, seed=0)
    saved = save_directions_safetensors(tmp_path / "directions.safetensors", {0: ld}, extra_metadata={"tag": "ok"})
    loaded, extra = load_directions_safetensors(saved)
    assert extra["tag"] == "ok"
    assert np.allclose(loaded[0].neutral_mean, ld.neutral_mean, atol=1e-5)
    assert np.allclose(loaded[0].U_pressure, ld.U_pressure, atol=1e-5)
