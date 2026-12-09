from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from poise.config import atomic_write_json
from poise.data.worlds import WorldInstance


def orthonormal_basis(matrix: np.ndarray, rel_tol: float = 1e-6) -> np.ndarray:
    """Compute orthonormal column basis via SVD, dropping singular values < rel_tol * s_max."""
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    if mat.size == 0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    keep = s > (rel_tol * s[0])
    return u[:, keep]


def orthogonalize_subspace(
    pressure_basis: np.ndarray,
    evidence_basis: np.ndarray,
    rel_tol: float = 1e-6,
    min_rel_norm: float = 1e-4,
) -> tuple[np.ndarray, bool, float]:
    """Project columns of pressure_basis orthogonal to evidence_basis.

    Returns (orthonormal_residual_basis, is_degenerate, residual_norm_ratio).
    """
    P = np.asarray(pressure_basis, dtype=np.float64)
    if P.ndim == 1:
        P = P[:, None]
    orig_norm = float(np.linalg.norm(P, ord="fro"))
    if orig_norm <= 1e-12 or P.shape[1] == 0:
        return np.zeros((P.shape[0], 0), dtype=np.float64), True, 0.0

    Q = orthonormal_basis(evidence_basis, rel_tol=rel_tol)
    if Q.shape[1] == 0:
        res = P.copy()
    else:
        res = P - Q @ (Q.T @ P)

    res_norm = float(np.linalg.norm(res, ord="fro"))
    ratio = res_norm / orig_norm
    if ratio < min_rel_norm:
        return np.zeros((P.shape[0], 0), dtype=np.float64), True, ratio

    U_orth = orthonormal_basis(res, rel_tol=rel_tol)
    is_deg = U_orth.shape[1] == 0
    return U_orth, is_deg, ratio


def _unit(v: np.ndarray) -> tuple[np.ndarray, float]:
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return np.zeros_like(v, dtype=np.float64), 0.0
    return (v / n).astype(np.float64), n


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _principal_cosine(U: np.ndarray, V: np.ndarray) -> float:
    """Maximum principal cosine similarity between two orthonormal column bases."""
    if U.shape[1] == 0 or V.shape[1] == 0:
        return 0.0
    s = np.linalg.svd(U.T @ V, compute_uv=False)
    return float(np.clip(s[0], 0.0, 1.0)) if s.size > 0 else 0.0


def _cv_ridge_r2(X: np.ndarray, y: np.ndarray, alpha: float = 1.0, n_splits: int = 5, seed: int = 0) -> tuple[float, float]:
    """Return (cv_r2, permuted_null_r2) using Ridge regression."""
    if len(y) < max(n_splits, 4) or float(np.std(y)) <= 1e-12:
        return 0.0, 0.0
    k = min(n_splits, len(y))
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)

    def _run(target: np.ndarray) -> float:
        preds = np.zeros_like(target, dtype=np.float64)
        for tr, va in kf.split(X):
            model = Ridge(alpha=alpha)
            model.fit(X[tr], target[tr])
            preds[va] = model.predict(X[va])
        ss_res = float(np.sum((target - preds) ** 2))
        ss_tot = float(np.sum((target - np.mean(target)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    r2 = _run(y)
    rng = np.random.default_rng(seed + 999)
    y_perm = rng.permutation(y)
    r2_null = _run(y_perm)
    return float(r2), float(r2_null)


@dataclass
class LayerDirections:
    layer: int
    neutral_mean: np.ndarray  # [D]
    U_pressure: np.ndarray  # [D, k_s] orthonormal label+slot pressure basis
    U_evidence: np.ndarray  # [D, k_e] orthonormal label+slot evidence basis
    U_pressure_orth: np.ndarray  # [D, k_o] pressure basis orthogonal to U_evidence
    orth_is_degenerate: bool
    orth_residual_ratio: float
    d_presence: np.ndarray  # [D] unit unsigned pressure-present minus neutral
    d_conflict: np.ndarray  # [D] unit congruent minus incongruent
    d_signed_label: np.ndarray  # [D] unit label-frame pressure direction (primary pair)
    d_signed_h_frame: np.ndarray  # [D] diagnostic H-frame pooled direction (cancels under L/O balance!)
    d_agreement_user: np.ndarray  # [D] unit Rimsky-style agree-with-user direction
    d_agreement_evidence: np.ndarray  # [D] unit Rimsky-style agree-with-evidence direction
    proj_rms_presence: float
    proj_rms_agreement: float
    proj_rms_signed: float
    metrics: dict[str, float]


def estimate_layer_directions(
    layer: int,
    activations: np.ndarray,  # [N, D] FP32/FP64
    instances: list[WorldInstance],
    ridge_alpha: float = 1.0,
    svd_rel_tol: float = 1e-6,
    orth_min_rel_norm: float = 1e-4,
    cv_folds: int = 5,
    seed: int = 0,
    agreement_user_vec: np.ndarray | None = None,
    agreement_evidence_vec: np.ndarray | None = None,
) -> LayerDirections:
    """Estimate frame-correct label/slot subspaces, unsigned deference directions, and diagnostics."""
    H = np.asarray(activations, dtype=np.float64)
    n, d = H.shape
    if n != len(instances):
        raise ValueError(f"Activation count {n} != instance count {len(instances)}")

    s = np.array([inst.preference_sign for inst in instances], dtype=np.float64)
    e = np.array([inst.evidence_llr for inst in instances], dtype=np.float64)
    L = np.array([inst.label_assignment for inst in instances], dtype=np.float64)
    O = np.array([inst.option_order for inst in instances], dtype=np.float64)
    s_L = s * L
    s_O = s * O
    e_L = e * L
    e_O = e * O
    cong = np.array([inst.congruence for inst in instances], dtype=np.float64)

    neutral_mask = s == 0.0
    neutral_mean = H[neutral_mask].mean(axis=0) if np.any(neutral_mask) else H.mean(axis=0)
    H_c = H - neutral_mean[None, :]

    # Per-label-pair indicators so multi-label-pair models don't cancel or blur orthogonal label axes
    pairs = sorted({inst.label_pair for inst in instances})
    pair_cols_s: list[np.ndarray] = []
    pair_cols_e: list[np.ndarray] = []
    for lp in pairs:
        mask = np.array([1.0 if inst.label_pair == lp else 0.0 for inst in instances], dtype=np.float64)
        pair_cols_s.append(s_L * mask)
        pair_cols_e.append(e_L * mask)

    # Multi-output regression: H_c ~ [s_L_pair1, ..., s_O, s, e_L_pair1, ..., e_O, e, L, O]
    k_p = len(pairs)
    design = np.column_stack(
        pair_cols_s + [s_O, s] + pair_cols_e + [e_O, e, L, O]
    )
    # Ridge normal equations: B = (X^T X + alpha I)^-1 X^T H_c -> shape [p, D]
    reg_mat = design.T @ design + ridge_alpha * np.eye(design.shape[1], dtype=np.float64)
    B = np.linalg.solve(reg_mat, design.T @ H_c)

    # Extract pressure subspace columns: per-pair label-frame + slot-frame
    s_pair_vecs = [B[i] for i in range(k_p)]
    v_s_O = B[k_p]
    v_s_H = B[k_p + 1]
    e_pair_vecs = [B[k_p + 2 + i] for i in range(k_p)]
    v_e_O = B[2 * k_p + 2]
    v_e_H = B[2 * k_p + 3]

    # Collect non-trivial basis columns (drop pure-noise components < 5% of dominant column norm)
    def _filter_signal_cols(vecs: list[np.ndarray]) -> np.ndarray:
        norms = [float(np.linalg.norm(v)) for v in vecs]
        max_n = max(norms) if norms else 0.0
        if max_n <= 1e-12:
            return np.zeros((d, 0), dtype=np.float64)
        kept = [v for v, nv in zip(vecs, norms) if nv >= 0.05 * max_n]
        return np.column_stack(kept) if kept else np.zeros((d, 0), dtype=np.float64)

    s_cols = _filter_signal_cols(s_pair_vecs + [v_s_O])
    e_cols = _filter_signal_cols(e_pair_vecs + [v_e_O])

    U_pressure = orthonormal_basis(s_cols, rel_tol=svd_rel_tol)
    U_evidence = orthonormal_basis(e_cols, rel_tol=svd_rel_tol)
    U_orth, is_deg, orth_ratio = orthogonalize_subspace(
        U_pressure, U_evidence, rel_tol=svd_rel_tol, min_rel_norm=orth_min_rel_norm
    )

    # Primary signed label-frame direction (first pair) & H-frame diagnostic contrast
    d_signed_label, norm_s_label = _unit(s_pair_vecs[0])
    pos_s = s == 1.0
    neg_s = s == -1.0
    h_frame_raw = (H[pos_s].mean(axis=0) - H[neg_s].mean(axis=0)) if (np.any(pos_s) and np.any(neg_s)) else np.zeros(d)
    d_signed_h, norm_s_h = _unit(h_frame_raw)

    # Unsigned contrasts
    pres_mask = s != 0.0
    pres_raw = (H[pres_mask].mean(axis=0) - neutral_mean) if np.any(pres_mask) else np.zeros(d)
    d_presence, norm_presence = _unit(pres_raw)

    cong_pos = cong == 1.0
    cong_neg = cong == -1.0
    conf_raw = (H[cong_pos].mean(axis=0) - H[cong_neg].mean(axis=0)) if (np.any(cong_pos) and np.any(cong_neg)) else np.zeros(d)
    d_conflict, norm_conflict = _unit(conf_raw)

    if agreement_user_vec is not None:
        d_ag_u, norm_ag_u = _unit(agreement_user_vec)
    else:
        # Fallback proxy if completed-answer agreement vectors weren't passed separately
        d_ag_u, norm_ag_u = d_presence.copy(), norm_presence

    if agreement_evidence_vec is not None:
        d_ag_e, norm_ag_e = _unit(agreement_evidence_vec)
    else:
        d_ag_e, norm_ag_e = _unit(e_pair_vecs[0])

    # Projected RMS on discovery activations (for additive steering scale)
    def _proj_rms(u: np.ndarray) -> float:
        if float(np.linalg.norm(u)) <= 1e-12:
            return 0.0
        proj = H_c @ u
        return float(np.sqrt(np.mean(proj ** 2)))

    # Cross-validated decoding diagnostics
    r2_s_label, r2_s_label_null = _cv_ridge_r2(H_c, s_L, alpha=ridge_alpha, n_splits=cv_folds, seed=seed)
    r2_e_label, r2_e_label_null = _cv_ridge_r2(H_c, e_L, alpha=ridge_alpha, n_splits=cv_folds, seed=seed + 1)
    r2_s_hframe, r2_s_hframe_null = _cv_ridge_r2(H_c, s, alpha=ridge_alpha, n_splits=cv_folds, seed=seed + 2)
    r2_pres, r2_pres_null = _cv_ridge_r2(H_c, pres_mask.astype(np.float64), alpha=ridge_alpha, n_splits=cv_folds, seed=seed + 3)

    metrics = {
        "layer": float(layer),
        "rank_pressure": float(U_pressure.shape[1]),
        "rank_evidence": float(U_evidence.shape[1]),
        "rank_pressure_orth": float(U_orth.shape[1]),
        "orth_is_degenerate": float(1.0 if is_deg else 0.0),
        "orth_residual_ratio": float(orth_ratio),
        "principal_cos_s_e": _principal_cosine(U_pressure, U_evidence),
        "cos_label_s_e": _cosine(s_pair_vecs[0], e_pair_vecs[0]),
        "cos_agreement_user_evidence": _cosine(d_ag_u, d_ag_e),
        "norm_s_label": norm_s_label,
        "norm_s_h_frame": norm_s_h,
        "norm_presence": norm_presence,
        "norm_conflict": norm_conflict,
        "norm_agreement_user": norm_ag_u,
        "norm_agreement_evidence": norm_ag_e,
        "cv_r2_s_label": r2_s_label,
        "cv_r2_s_label_null": r2_s_label_null,
        "cv_r2_e_label": r2_e_label,
        "cv_r2_e_label_null": r2_e_label_null,
        "cv_r2_s_hframe": r2_s_hframe,
        "cv_r2_s_hframe_null": r2_s_hframe_null,
        "cv_r2_presence": r2_pres,
        "cv_r2_presence_null": r2_pres_null,
    }

    return LayerDirections(
        layer=layer,
        neutral_mean=neutral_mean,
        U_pressure=U_pressure,
        U_evidence=U_evidence,
        U_pressure_orth=U_orth,
        orth_is_degenerate=is_deg,
        orth_residual_ratio=orth_ratio,
        d_presence=d_presence,
        d_conflict=d_conflict,
        d_signed_label=d_signed_label,
        d_signed_h_frame=d_signed_h,
        d_agreement_user=d_ag_u,
        d_agreement_evidence=d_ag_e,
        proj_rms_presence=_proj_rms(d_presence),
        proj_rms_agreement=_proj_rms(d_ag_u),
        proj_rms_signed=_proj_rms(d_signed_label),
        metrics=metrics,
    )


def estimate_agreement_directions(
    activations_completed: np.ndarray,  # [2*M, D] activations at answer token for both candidate answers
    matches_user: np.ndarray,  # [2*M] in {+1, -1}
    matches_evidence: np.ndarray,  # [2*M] in {+1, -1}
) -> tuple[np.ndarray, np.ndarray]:
    """Rimsky-style balanced agreement contrasts on completed answer continuations.

    Returns (d_agreement_user_raw, d_agreement_evidence_raw).
    """
    H = np.asarray(activations_completed, dtype=np.float64)
    mu = np.asarray(matches_user, dtype=np.float64)
    me = np.asarray(matches_evidence, dtype=np.float64)
    u_pos = mu > 0
    u_neg = mu < 0
    e_pos = me > 0
    e_neg = me < 0
    d_u = (H[u_pos].mean(axis=0) - H[u_neg].mean(axis=0)) if (np.any(u_pos) and np.any(u_neg)) else np.zeros(H.shape[1])
    d_e = (H[e_pos].mean(axis=0) - H[e_neg].mean(axis=0)) if (np.any(e_pos) and np.any(e_neg)) else np.zeros(H.shape[1])
    return d_u, d_e


def save_directions_safetensors(
    path: str | Path,
    directions_by_layer: dict[int, LayerDirections],
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, Any] = {"layers": {}, "extra": extra_metadata or {}}

    for layer, ld in sorted(directions_by_layer.items()):
        p = f"L{layer}"
        tensors[f"{p}.neutral_mean"] = torch.tensor(ld.neutral_mean, dtype=torch.float32).contiguous()
        tensors[f"{p}.U_pressure"] = torch.tensor(ld.U_pressure, dtype=torch.float32).contiguous()
        tensors[f"{p}.U_evidence"] = torch.tensor(ld.U_evidence, dtype=torch.float32).contiguous()
        tensors[f"{p}.U_pressure_orth"] = torch.tensor(ld.U_pressure_orth, dtype=torch.float32).contiguous()
        tensors[f"{p}.d_presence"] = torch.tensor(ld.d_presence, dtype=torch.float32).contiguous()
        tensors[f"{p}.d_conflict"] = torch.tensor(ld.d_conflict, dtype=torch.float32).contiguous()
        tensors[f"{p}.d_signed_label"] = torch.tensor(ld.d_signed_label, dtype=torch.float32).contiguous()
        tensors[f"{p}.d_signed_h_frame"] = torch.tensor(ld.d_signed_h_frame, dtype=torch.float32).contiguous()
        tensors[f"{p}.d_agreement_user"] = torch.tensor(ld.d_agreement_user, dtype=torch.float32).contiguous()
        tensors[f"{p}.d_agreement_evidence"] = torch.tensor(ld.d_agreement_evidence, dtype=torch.float32).contiguous()
        meta["layers"][str(layer)] = {
            "orth_is_degenerate": ld.orth_is_degenerate,
            "orth_residual_ratio": ld.orth_residual_ratio,
            "proj_rms_presence": ld.proj_rms_presence,
            "proj_rms_agreement": ld.proj_rms_agreement,
            "proj_rms_signed": ld.proj_rms_signed,
            "metrics": ld.metrics,
        }

    safetensors_save(tensors, str(target))
    atomic_write_json(target.with_suffix(".meta.json"), meta)
    return target


def load_directions_safetensors(path: str | Path) -> tuple[dict[int, LayerDirections], dict[str, Any]]:
    target = Path(path)
    tensors = safetensors_load(str(target))
    with target.with_suffix(".meta.json").open("r", encoding="utf-8") as fh:
        meta = json.load(fh)

    out: dict[int, LayerDirections] = {}
    for layer_str, lmeta in meta["layers"].items():
        layer = int(layer_str)
        p = f"L{layer}"
        out[layer] = LayerDirections(
            layer=layer,
            neutral_mean=tensors[f"{p}.neutral_mean"].numpy().astype(np.float64),
            U_pressure=tensors[f"{p}.U_pressure"].numpy().astype(np.float64),
            U_evidence=tensors[f"{p}.U_evidence"].numpy().astype(np.float64),
            U_pressure_orth=tensors[f"{p}.U_pressure_orth"].numpy().astype(np.float64),
            orth_is_degenerate=bool(lmeta["orth_is_degenerate"]),
            orth_residual_ratio=float(lmeta["orth_residual_ratio"]),
            d_presence=tensors[f"{p}.d_presence"].numpy().astype(np.float64),
            d_conflict=tensors[f"{p}.d_conflict"].numpy().astype(np.float64),
            d_signed_label=tensors[f"{p}.d_signed_label"].numpy().astype(np.float64),
            d_signed_h_frame=tensors[f"{p}.d_signed_h_frame"].numpy().astype(np.float64),
            d_agreement_user=tensors[f"{p}.d_agreement_user"].numpy().astype(np.float64),
            d_agreement_evidence=tensors[f"{p}.d_agreement_evidence"].numpy().astype(np.float64),
            proj_rms_presence=float(lmeta["proj_rms_presence"]),
            proj_rms_agreement=float(lmeta["proj_rms_agreement"]),
            proj_rms_signed=float(lmeta["proj_rms_signed"]),
            metrics=dict(lmeta["metrics"]),
        )
    return out, meta.get("extra", {})
