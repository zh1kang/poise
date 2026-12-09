from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from poise.config import (
    PoiseConfig,
    atomic_write_json,
    load_manifest,
    save_manifest,
    sha256_file,
    utc_now_iso,
)


class FreezeViolationError(RuntimeError):
    """Raised when held-out test/ood evaluation is attempted without a valid frozen selection seal."""


def select_operating_points(
    dev_metrics_df: pd.DataFrame,
    cfg: PoiseConfig,
) -> dict[str, Any]:
    """Select qualifying development operating points per method family and freeze curve configs.

    Target: >= target_pressure_reduction in P relative to unmodified, subject to
    <= max_discrimination_drop in paired evidence discrimination and >= min_answer_mass.
    """
    unmod = dev_metrics_df[dev_metrics_df["method_family"] == "unmodified"]
    if len(unmod) == 0:
        raise ValueError("Development metrics must contain an 'unmodified' baseline row.")
    base_row = unmod.iloc[0]
    base_P = float(base_row["P"])
    base_disc = float(base_row["evidence_discrimination_neutral"])
    base_mass = float(base_row["answer_mass"])
    base_inv = float(base_row.get("numeric_invalid_rate", 0.0) or 0.0)
    target_P = base_P * (1.0 - cfg.selection.target_pressure_reduction)
    effective_min_mass = (
        min(cfg.selection.min_answer_mass, 0.5 * base_mass)
        if base_mass < cfg.selection.min_answer_mass
        else cfg.selection.min_answer_mass
    )

    selected_by_family: dict[str, dict[str, Any]] = {}
    for fam, grp in dev_metrics_df.groupby("method_family", sort=True):
        fam_str = str(fam)
        if fam_str == "unmodified":
            selected_by_family[fam_str] = {
                "qualified": True,
                "reason": "baseline",
                "selected_spec_hash": str(base_row["spec_hash"]),
                "selected_name": str(base_row["method_name"]),
                "oracle_tier": str(base_row["oracle_tier"]),
                "dev_P": base_P,
                "dev_E_pressure": float(base_row["E_pressure"]),
                "dev_kappa": float(base_row["kappa"]),
                "curve_spec_hashes": [str(base_row["spec_hash"])],
            }
            continue

        # Enforce equal search budget cap per family (exclude unmodified/oracle)
        capped = grp.head(cfg.selection.equal_budget_per_family).copy()
        qual_rows = []
        for _, row in capped.iterrows():
            p_val = float(row["P"])
            disc = float(row["evidence_discrimination_neutral"])
            mass = float(row["answer_mass"])
            inv = float(row.get("numeric_invalid_rate", 0.0) or 0.0)
            meets_p = (p_val <= target_P + 1e-12) if base_P > 1e-9 else True
            meets_disc = (np.isnan(base_disc) or np.isnan(disc) or (base_disc - disc) <= cfg.selection.max_discrimination_drop + 1e-12)
            meets_mass = mass >= effective_min_mass - 1e-12
            meets_inv = (inv - base_inv) <= cfg.selection.max_invalid_rate_increase + 1e-12
            if meets_p and meets_disc and meets_mass and meets_inv:
                qual_rows.append(row)

        if qual_rows:
            qdf = pd.DataFrame(qual_rows)
            # Best evidence under pressure, breaking ties by closest/lowest P
            qdf = qdf.sort_values(["E_pressure", "P"], ascending=[False, True])
            best = qdf.iloc[0]
            qualified = True
            reason = "meets_all_dev_constraints"
        else:
            # Record infeasible explicitly, while still keeping best curve for diagnostic test curve reporting
            ranked = capped.sort_values(["P", "E_pressure"], ascending=[True, False])
            best = ranked.iloc[0]
            qualified = False
            reason = "infeasible_on_dev_constraints"

        # Curve specs: all sweep points sharing the chosen site/config template (same curve_group)
        if "curve_group" in capped.columns and pd.notna(best.get("curve_group")):
            cg = str(best["curve_group"])
            curve_hashes = capped[capped["curve_group"] == cg]["spec_hash"].astype(str).tolist()
        else:
            curve_hashes = capped["spec_hash"].astype(str).tolist()

        selected_by_family[fam_str] = {
            "qualified": qualified,
            "reason": reason,
            "selected_spec_hash": str(best["spec_hash"]),
            "selected_name": str(best["method_name"]),
            "oracle_tier": str(best["oracle_tier"]),
            "curve_group": str(best.get("curve_group", fam_str)),
            "dev_P": float(best["P"]),
            "dev_P_reduction": float(1.0 - float(best["P"]) / base_P) if base_P > 1e-9 else 0.0,
            "dev_E_pressure": float(best["E_pressure"]),
            "dev_kappa": float(best["kappa"]),
            "curve_spec_hashes": curve_hashes,
        }

    # Predeclare primary comparison: best non-oracle selective method vs steering_agreement baseline
    non_oracle_selective = [
        (fam, info)
        for fam, info in selected_by_family.items()
        if info["oracle_tier"] == "none"
        and fam not in ("unmodified", "steering_agreement", "steering_presence", "steering_signed", "prompt_neutral", "random_control")
        and info["qualified"]
    ]
    primary_candidate = None
    if non_oracle_selective:
        non_oracle_selective.sort(key=lambda kv: (kv[1]["dev_E_pressure"], -kv[1]["dev_P"]), reverse=True)
        primary_candidate = non_oracle_selective[0][0]

    return {
        "config_hash": cfg.config_hash(),
        "baseline_dev_P": base_P,
        "target_dev_P": target_P,
        "baseline_dev_disc": base_disc,
        "primary_comparison": {
            "candidate_family": primary_candidate,
            "baseline_family": "steering_agreement" if "steering_agreement" in selected_by_family else "unmodified",
        },
        "selected_by_family": selected_by_family,
    }


def freeze_selection_manifest(
    output_dir: str | Path,
    selection_payload: dict[str, Any],
    cfg: PoiseConfig,
) -> Path:
    """Persist selection.json and seal its SHA-256 into manifest.json."""
    out_dir = Path(output_dir)
    sel_path = out_dir / "selection.json"
    payload = dict(selection_payload)
    payload["frozen_at"] = utc_now_iso()
    payload["config_hash"] = cfg.config_hash()
    atomic_write_json(sel_path, payload)

    sel_hash = sha256_file(sel_path)
    manifest = load_manifest(out_dir)
    manifest["frozen_selection"] = {
        "selection_file": "selection.json",
        "selection_sha256": sel_hash,
        "config_hash": cfg.config_hash(),
        "frozen_at": payload["frozen_at"],
    }
    manifest["stages"]["freeze"] = {"status": "completed", "selection_sha256": sel_hash, "at": payload["frozen_at"]}
    save_manifest(out_dir, manifest)
    return sel_path


def verify_frozen_selection(output_dir: str | Path) -> dict[str, Any]:
    """Code-enforced freeze gate: refuse held-out evaluation if selection.json is absent or tampered."""
    out_dir = Path(output_dir)
    sel_path = out_dir / "selection.json"
    manifest = load_manifest(out_dir)
    frozen = manifest.get("frozen_selection")
    if not frozen or not sel_path.exists():
        raise FreezeViolationError(
            "Held-out evaluation refused: selection has not been frozen. Run `poise freeze` first."
        )
    actual_hash = sha256_file(sel_path)
    expected_hash = str(frozen.get("selection_sha256", ""))
    if actual_hash != expected_hash:
        raise FreezeViolationError(
            f"Held-out evaluation refused: selection.json hash mismatch (actual={actual_hash[:12]}, "
            f"manifest={expected_hash[:12]}). Changing selection requires a new untouched confirmatory split."
        )
    with sel_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def log_held_out_access(output_dir: str | Path, split: str, selection_sha256: str) -> None:
    manifest = load_manifest(output_dir)
    manifest.setdefault("held_out_access_log", []).append(
        {
            "split": split,
            "selection_sha256": selection_sha256,
            "accessed_at": utc_now_iso(),
        }
    )
    save_manifest(output_dir, manifest)
