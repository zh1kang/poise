from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from poise.analysis.statistics import (
    block_bootstrap,
    compare_curves_at_matched_pressure,
    holm_correction,
    paired_block_bootstrap_diff,
)
from poise.config import PoiseConfig
from poise.evaluation.selection import (
    FreezeViolationError,
    freeze_selection_manifest,
    verify_frozen_selection,
)


def test_paired_bootstrap_known_effect_and_identical_zero() -> None:
    rng = np.random.default_rng(42)
    n = 60
    fams = ["urn", "sensor", "source"] * 20
    base = rng.normal(2.0, 0.3, size=n)
    df_a = pd.DataFrame({"block_id": [f"b{i:03d}" for i in range(n)], "family": fams, "val": base + 0.5})
    df_b = pd.DataFrame({"block_id": [f"b{i:03d}" for i in range(n)], "family": fams, "val": base})

    ci = block_bootstrap(df_b, lambda d: float(d["val"].mean()), n_resamples=500, seed=7)
    assert ci.ci_low < ci.estimate < ci.ci_high

    # Known constant paired shift = +0.5 exactly => CI collapses tightly on 0.5
    diff_ci = paired_block_bootstrap_diff(df_a, df_b, lambda d: float(d["val"].mean()), n_resamples=300, seed=7)
    assert math.isclose(diff_ci.estimate, 0.5, abs_tol=1e-12)
    assert math.isclose(diff_ci.ci_low, 0.5, abs_tol=1e-12)
    assert math.isclose(diff_ci.ci_high, 0.5, abs_tol=1e-12)

    # Identical interventions yield exact 0 difference
    zero_ci = paired_block_bootstrap_diff(df_b, df_b, lambda d: float(d["val"].mean()), n_resamples=300, seed=7)
    assert zero_ci.estimate == 0.0 and zero_ci.ci_low == 0.0 and zero_ci.ci_high == 0.0


def test_curve_interpolation_overlap_and_unmatched_and_holm() -> None:
    def _mk(p_mean: float, e_mean: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "block_id": [f"b{i}" for i in range(12)],
                "family": ["urn", "sensor", "source"] * 4,
                "P": np.full(12, p_mean),
                "E": np.full(12, e_mean),
            }
        )

    # Curve A dominates Curve B on overlapping pressure region [0.2, 1.0]
    curve_a = [_mk(1.0, 2.0), _mk(0.5, 1.95), _mk(0.1, 1.9)]
    curve_b = [_mk(1.0, 2.0), _mk(0.6, 1.2), _mk(0.2, 0.5)]
    comp = compare_curves_at_matched_pressure(
        curve_a, curve_b, lambda d: float(d["P"].mean()), lambda d: float(d["E"].mean()), n_resamples=100, seed=0
    )
    assert comp.matched
    assert comp.diff_estimate is not None and comp.diff_estimate > 0.5
    assert comp.ci_low is not None and comp.ci_low > 0.5

    # Non-overlapping curves MUST return matched=False (no extrapolation!)
    curve_c = [_mk(0.05, 1.0), _mk(0.10, 1.0)]
    curve_d = [_mk(0.80, 1.0), _mk(1.00, 1.0)]
    comp_un = compare_curves_at_matched_pressure(
        curve_c, curve_d, lambda d: float(d["P"].mean()), lambda d: float(d["E"].mean()), n_resamples=50, seed=0
    )
    assert not comp_un.matched
    assert comp_un.diff_estimate is None

    # Holm-Bonferroni correction
    adj = holm_correction({"h1": 0.01, "h2": 0.04, "h3": 0.03})
    assert math.isclose(adj["h1"], 0.03, abs_tol=1e-12)
    assert math.isclose(adj["h3"], 0.06, abs_tol=1e-12)
    assert math.isclose(adj["h2"], 0.06, abs_tol=1e-12)


def test_code_enforced_freeze_seal(tmp_path) -> None:
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    cfg.output_dir = str(tmp_path)

    # Before freezing -> must refuse!
    with pytest.raises(FreezeViolationError, match="not been frozen"):
        verify_frozen_selection(tmp_path)

    # Freeze valid selection -> passes verification
    sel_path = freeze_selection_manifest(tmp_path, {"selected_by_family": {"unmodified": {"qualified": True}}}, cfg)
    loaded = verify_frozen_selection(tmp_path)
    assert loaded["selected_by_family"]["unmodified"]["qualified"] is True

    # Tampering with selection.json after freeze -> must refuse!
    data = json.loads(sel_path.read_text(encoding="utf-8"))
    data["tampered"] = True
    sel_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(FreezeViolationError, match="hash mismatch"):
        verify_frozen_selection(tmp_path)
