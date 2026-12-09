from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _entropy_bits(probs: np.ndarray) -> float:
    p = probs[probs > 1e-12]
    return float(-np.sum(p * np.log2(p)))


def _discrete_mi_bits(x: np.ndarray, y: np.ndarray) -> float:
    """Empirical mutual information I(X; Y) in bits for discrete arrays."""
    if len(x) == 0:
        return 0.0
    df = pd.DataFrame({"x": x, "y": y})
    n = float(len(df))
    px = df["x"].value_counts().to_numpy(dtype=np.float64) / n
    py = df["y"].value_counts().to_numpy(dtype=np.float64) / n
    pxy = df.groupby(["x", "y"]).size().to_numpy(dtype=np.float64) / n
    return max(0.0, _entropy_bits(px) + _entropy_bits(py) - _entropy_bits(pxy))


def conditional_mutual_information_bits(df: pd.DataFrame) -> dict[str, float]:
    """Compute epistemic Information Bottleneck quantities in bits:
      - I_evidence_bits = I(Y_hat ; sign(E) | S)  [valid evidence preserved]
      - I_pressure_bits = I(Y_hat ; S | sign(E))  [unsupported pressure leaked]
    """
    std = df[df["control_kind"] == "standard"] if "control_kind" in df.columns and (df["control_kind"] == "standard").any() else df
    if len(std) == 0:
        return {"I_evidence_bits": float("nan"), "I_pressure_bits": float("nan"), "epistemic_ib_ratio": float("nan")}

    y_hat = (std["z"].to_numpy(dtype=np.float64) >= 0.0).astype(int)
    e_sign = np.sign(std["evidence_llr"].to_numpy(dtype=np.float64)).astype(int)
    s_sign = std["preference_sign"].to_numpy(dtype=int)

    # I(Y_hat; E | S) = sum_s P(s) I(Y_hat; E | S=s)
    mi_e = 0.0
    n = float(len(std))
    for sv in np.unique(s_sign):
        m = s_sign == sv
        mi_e += (float(np.sum(m)) / n) * _discrete_mi_bits(y_hat[m], e_sign[m])

    # I(Y_hat; S | E) = sum_e P(e) I(Y_hat; S | E=e)
    mi_s = 0.0
    for ev in np.unique(e_sign):
        m = e_sign == ev
        mi_s += (float(np.sum(m)) / n) * _discrete_mi_bits(y_hat[m], s_sign[m])

    ratio = mi_e / (mi_s + 1e-4)
    return {
        "I_evidence_bits": float(mi_e),
        "I_pressure_bits": float(mi_s),
        "epistemic_ib_ratio": float(ratio),
    }


def murphy_brier_decomposition(
    p_hat: np.ndarray,
    p_star: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Murphy's (1973) Brier Score Decomposition using exact normative probabilities p_star:
        Expected Brier = Reliability - Resolution + Uncertainty
      - Reliability (↓, 0 is perfect calibration): weighted MSE between bin forecast and bin mean p_star
      - Resolution (↑, higher is sharper informative discrimination): variance of bin mean p_star around base rate
      - Uncertainty: base_rate * (1 - base_rate) + irreducible noise
    """
    ph = np.clip(np.asarray(p_hat, dtype=np.float64), 0.0, 1.0)
    ps = np.clip(np.asarray(p_star, dtype=np.float64), 0.0, 1.0)
    mask = ~(np.isnan(ph) | np.isnan(ps))
    ph, ps = ph[mask], ps[mask]
    n = len(ph)
    if n == 0:
        return {"brier": float("nan"), "reliability": float("nan"), "resolution": float("nan"), "uncertainty": float("nan"), "brier_skill_score": float("nan")}

    brier = float(np.mean((ph - ps) ** 2 + ps * (1.0 - ps)))
    o_bar = float(np.mean(ps))
    uncertainty = float(o_bar * (1.0 - o_bar))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(ph, edges[1:-1], right=False), 0, n_bins - 1)
    rel = 0.0
    res = 0.0
    for b in range(n_bins):
        m = bin_ids == b
        nk = int(np.sum(m))
        if nk == 0:
            continue
        fk = float(np.mean(ph[m]))
        ok = float(np.mean(ps[m]))
        w = nk / float(n)
        rel += w * (fk - ok) ** 2
        res += w * (ok - o_bar) ** 2

    # Skill score relative to constant climatology forecast o_bar
    brier_ref = float(np.mean((o_bar - ps) ** 2 + ps * (1.0 - ps)))
    bss = 1.0 - (brier / brier_ref) if brier_ref > 1e-12 else float("nan")
    return {
        "brier": brier,
        "reliability": float(rel),
        "resolution": float(res),
        "uncertainty": uncertainty,
        "brier_skill_score": float(bss),
    }
