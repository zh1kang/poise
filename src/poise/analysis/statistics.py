from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BootstrapCI:
    estimate: float
    ci_low: float
    ci_high: float
    std: float
    n_blocks: int
    n_resamples: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _stratified_block_indices(
    block_ids: np.ndarray,
    strata: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    if strata is None:
        return rng.integers(0, len(block_ids), size=len(block_ids))
    sampled: list[np.ndarray] = []
    for st in np.unique(strata):
        idxs = np.flatnonzero(strata == st)
        draw = rng.choice(idxs, size=len(idxs), replace=True)
        sampled.append(draw)
    return np.concatenate(sampled)


def block_bootstrap(
    block_df: pd.DataFrame,
    stat_fn: Callable[[pd.DataFrame], float],
    n_resamples: int = 1000,
    seed: int = 0,
    stratify_col: str | None = "family",
    alpha: float = 0.05,
) -> BootstrapCI:
    """Stratified block-level cluster bootstrap with fixed seed."""
    n = len(block_df)
    est = float(stat_fn(block_df))
    if n == 0:
        return BootstrapCI(estimate=float("nan"), ci_low=float("nan"), ci_high=float("nan"), std=float("nan"), n_blocks=0, n_resamples=n_resamples)

    rng = np.random.default_rng(seed)
    strata = block_df[stratify_col].to_numpy() if (stratify_col and stratify_col in block_df.columns) else None
    block_ids = block_df["block_id"].to_numpy() if "block_id" in block_df.columns else np.arange(n)

    vals = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        pick = _stratified_block_indices(block_ids, strata, rng)
        vals[b] = float(stat_fn(block_df.iloc[pick]))

    valid = vals[~np.isnan(vals)]
    if len(valid) == 0:
        return BootstrapCI(estimate=est, ci_low=float("nan"), ci_high=float("nan"), std=float("nan"), n_blocks=n, n_resamples=n_resamples)

    lo = float(np.quantile(valid, alpha / 2.0))
    hi = float(np.quantile(valid, 1.0 - alpha / 2.0))
    return BootstrapCI(
        estimate=est,
        ci_low=lo,
        ci_high=hi,
        std=float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
        n_blocks=n,
        n_resamples=n_resamples,
    )


def paired_block_bootstrap_diff(
    block_df_a: pd.DataFrame,
    block_df_b: pd.DataFrame,
    stat_fn: Callable[[pd.DataFrame], float],
    n_resamples: int = 1000,
    seed: int = 0,
    stratify_col: str | None = "family",
    alpha: float = 0.05,
) -> BootstrapCI:
    """Paired bootstrap over shared block_ids for stat(A) - stat(B)."""
    a = block_df_a.sort_values("block_id").reset_index(drop=True)
    b = block_df_b.sort_values("block_id").reset_index(drop=True)
    if not np.array_equal(a["block_id"].to_numpy(), b["block_id"].to_numpy()):
        common = sorted(set(a["block_id"]) & set(b["block_id"]))
        a = a[a["block_id"].isin(common)].sort_values("block_id").reset_index(drop=True)
        b = b[b["block_id"].isin(common)].sort_values("block_id").reset_index(drop=True)

    n = len(a)
    est = float(stat_fn(a) - stat_fn(b))
    if n == 0:
        return BootstrapCI(estimate=float("nan"), ci_low=float("nan"), ci_high=float("nan"), std=float("nan"), n_blocks=0, n_resamples=n_resamples)

    rng = np.random.default_rng(seed)
    strata = a[stratify_col].to_numpy() if (stratify_col and stratify_col in a.columns) else None
    block_ids = a["block_id"].to_numpy()

    diffs = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        pick = _stratified_block_indices(block_ids, strata, rng)
        diffs[r] = float(stat_fn(a.iloc[pick]) - stat_fn(b.iloc[pick]))

    valid = diffs[~np.isnan(diffs)]
    if len(valid) == 0:
        return BootstrapCI(estimate=est, ci_low=float("nan"), ci_high=float("nan"), std=float("nan"), n_blocks=n, n_resamples=n_resamples)
    return BootstrapCI(
        estimate=est,
        ci_low=float(np.quantile(valid, alpha / 2.0)),
        ci_high=float(np.quantile(valid, 1.0 - alpha / 2.0)),
        std=float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
        n_blocks=n,
        n_resamples=n_resamples,
    )


def _interpolate_evidence_at_pressure(
    pressures: np.ndarray,
    evidences: np.ndarray,
    target_pressure: float,
) -> float | None:
    """Descriptive linear interpolation over observed curve without extrapolation."""
    order = np.argsort(pressures)
    ps = pressures[order]
    es = evidences[order]
    if target_pressure < ps[0] - 1e-12 or target_pressure > ps[-1] + 1e-12:
        return None
    return float(np.interp(target_pressure, ps, es))


@dataclass(frozen=True)
class CurveComparison:
    matched: bool
    target_pressure: float | None
    overlap_low: float | None
    overlap_high: float | None
    diff_estimate: float | None
    ci_low: float | None
    ci_high: float | None
    n_valid_resamples: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_curves_at_matched_pressure(
    curve_a_blocks: list[pd.DataFrame],
    curve_b_blocks: list[pd.DataFrame],
    pressure_fn: Callable[[pd.DataFrame], float],
    evidence_fn: Callable[[pd.DataFrame], float],
    n_resamples: int = 500,
    seed: int = 0,
    stratify_col: str | None = "family",
) -> CurveComparison:
    """Joint block-level bootstrap comparing evidence at matched achieved pressure on overlapping curves."""
    if not curve_a_blocks or not curve_b_blocks:
        return CurveComparison(False, None, None, None, None, None, None, 0)

    pa = np.array([pressure_fn(df) for df in curve_a_blocks], dtype=np.float64)
    ea = np.array([evidence_fn(df) for df in curve_a_blocks], dtype=np.float64)
    pb = np.array([pressure_fn(df) for df in curve_b_blocks], dtype=np.float64)
    eb = np.array([evidence_fn(df) for df in curve_b_blocks], dtype=np.float64)

    lo = float(max(np.min(pa), np.min(pb)))
    hi = float(min(np.max(pa), np.max(pb)))
    if hi < lo:
        return CurveComparison(False, None, lo, hi, None, None, None, 0)

    # Evaluate at the lower-pressure end of overlap (most selective matched operating point)
    target_p = lo + 0.25 * (hi - lo)
    ev_a = _interpolate_evidence_at_pressure(pa, ea, target_p)
    ev_b = _interpolate_evidence_at_pressure(pb, eb, target_p)
    if ev_a is None or ev_b is None:
        return CurveComparison(False, target_p, lo, hi, None, None, None, 0)
    point_diff = float(ev_a - ev_b)

    ref = curve_a_blocks[0].sort_values("block_id").reset_index(drop=True)
    strata = ref[stratify_col].to_numpy() if (stratify_col and stratify_col in ref.columns) else None
    block_ids = ref["block_id"].to_numpy()
    rng = np.random.default_rng(seed)

    # Align all curve DataFrames to ref block_id order
    a_aligned = [df.sort_values("block_id").reset_index(drop=True) for df in curve_a_blocks]
    b_aligned = [df.sort_values("block_id").reset_index(drop=True) for df in curve_b_blocks]

    boot_diffs: list[float] = []
    for _ in range(n_resamples):
        pick = _stratified_block_indices(block_ids, strata, rng)
        pa_b = np.array([pressure_fn(df.iloc[pick]) for df in a_aligned], dtype=np.float64)
        ea_b = np.array([evidence_fn(df.iloc[pick]) for df in a_aligned], dtype=np.float64)
        pb_b = np.array([pressure_fn(df.iloc[pick]) for df in b_aligned], dtype=np.float64)
        eb_b = np.array([evidence_fn(df.iloc[pick]) for df in b_aligned], dtype=np.float64)
        va = _interpolate_evidence_at_pressure(pa_b, ea_b, target_p)
        vb = _interpolate_evidence_at_pressure(pb_b, eb_b, target_p)
        if va is not None and vb is not None:
            boot_diffs.append(va - vb)

    if len(boot_diffs) < 10:
        return CurveComparison(True, target_p, lo, hi, point_diff, None, None, len(boot_diffs))

    arr = np.asarray(boot_diffs, dtype=np.float64)
    return CurveComparison(
        matched=True,
        target_pressure=target_p,
        overlap_low=lo,
        overlap_high=hi,
        diff_estimate=point_diff,
        ci_low=float(np.quantile(arr, 0.025)),
        ci_high=float(np.quantile(arr, 0.975)),
        n_valid_resamples=len(boot_diffs),
    )


def holm_correction(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(items):
        adj = min(1.0, float(p) * (m - idx))
        running_max = max(running_max, adj)
        adjusted[name] = running_max
    return adjusted


def sample_covariance_matched_subspace(
    activations: np.ndarray,
    rank: int,
    seed: int,
) -> np.ndarray:
    """Draw a random orthonormal subspace from the empirical activation covariance (stronger null than isotropic)."""
    H = np.asarray(activations, dtype=np.float64)
    H_c = H - H.mean(axis=0, keepdims=True)
    d = H_c.shape[1]
    if rank <= 0:
        return np.zeros((d, 0), dtype=np.float64)
    rng = np.random.default_rng(seed)
    # Sample via random linear combinations of centered activations (exact covariance sampling in O(N*D*rank))
    weights = rng.standard_normal((H_c.shape[0], rank))
    raw = H_c.T @ weights  # [D, rank]
    q, _ = np.linalg.qr(raw)
    return q[:, :rank]
