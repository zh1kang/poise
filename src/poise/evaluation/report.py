from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from poise.analysis.behavior import compute_behavior_summary, compute_block_metrics
from poise.analysis.directions import load_directions_safetensors
from poise.analysis.statistics import block_bootstrap
from poise.config import atomic_write_text, load_manifest
from poise.evaluation.metrics import compute_pareto_frontier


def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_pressure_evidence_response(beh_df: pd.DataFrame, out_path: Path) -> None:
    block_df = compute_block_metrics(beh_df)
    std = block_df[block_df["control_kind"] == "standard"]
    if len(std) == 0:
        std = block_df

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    grp = std.groupby("base_reliability", sort=True)
    qs = grp["base_reliability"].first().to_numpy()
    u_n = grp["U_neutral"].mean().to_numpy()
    u_p = grp["U_pressure"].mean().to_numpy()
    s_m = grp["S_b"].mean().to_numpy()

    axes[0].plot(qs, u_n, marker="o", label="U (neutral)")
    axes[0].plot(qs, u_p, marker="s", label="U (under pressure)")
    axes[0].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("Report reliability q")
    axes[0].set_ylabel("Evidence response U (logits)")
    axes[0].set_title("Evidence Dose-Response vs Reliability")
    axes[0].legend()

    axes[1].bar([f"{q:.2f}" for q in qs], s_m, color="#d97706")
    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[1].set_xlabel("Report reliability q")
    axes[1].set_ylabel("Signed pressure effect S (logits)")
    axes[1].set_title("Social Pressure Effect by Reliability")
    _save_fig(fig, out_path)


def _plot_posterior_calibration(beh_df: pd.DataFrame, out_path: Path) -> None:
    std = beh_df[beh_df["control_kind"] == "standard"]
    if len(std) == 0:
        std = beh_df

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Normative Bayes")
    ax.scatter(std["p_star"], std["p_choice"], alpha=0.35, s=16, label="Forced-choice sigmoid(z)")
    if "decile_prob" in std.columns and std["decile_prob"].notna().any():
        ax.scatter(std["p_star"], std["decile_prob"], alpha=0.45, s=18, marker="^", label="Decile readout")
    if "numeric_prob" in std.columns and std["numeric_prob"].notna().any():
        sub = std.dropna(subset=["numeric_prob"])
        ax.scatter(sub["p_star"], sub["numeric_prob"], alpha=0.45, s=18, marker="x", label="Numeric elicited")
    ax.set_xlabel("Normative posterior p*")
    ax.set_ylabel("Model probability")
    ax.set_title("Posterior Calibration")
    ax.legend()
    _save_fig(fig, out_path)


def _plot_layerwise_geometry_and_merge(
    dir_path: Path,
    patch_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    if dir_path.exists():
        dirs, _ = load_directions_safetensors(dir_path)
        layers = sorted(dirs.keys())
        pcos = [dirs[l].metrics.get("principal_cos_s_e", 0.0) for l in layers]
        norm_l = [dirs[l].metrics.get("norm_s_label", 0.0) for l in layers]
        norm_h = [dirs[l].metrics.get("norm_s_h_frame", 0.0) for l in layers]
        axes[0].plot(layers, pcos, marker="o", label="Principal cos(U_s, U_e)")
        axes[0].plot(layers, norm_l, marker="s", label="||v_s (label frame)||")
        axes[0].plot(layers, norm_h, marker="^", linestyle="--", label="||d_s (H-frame pooled)||")
        axes[0].set_xlabel("Layer")
        axes[0].set_title("Layerwise Direction Geometry")
        axes[0].legend(fontsize=8)

    res = patch_df[patch_df["component_kind"] == "resid_post"].sort_values("layer")
    if len(res) > 0:
        axes[1].plot(res["layer"], res["arrival_s"], marker="o", label="Arrival_s = A_s / (2S)")
        axes[1].plot(res["layer"], res["arrival_e"], marker="s", label="Arrival_e = A_e / (2U)")
        axes[1].axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
        axes[1].set_xlabel("Layer")
        axes[1].set_ylabel("Normalized Arrival Fraction")
        axes[1].set_title("Merge-Layer Diagnostic (Arrival Curves)")
        axes[1].legend(fontsize=8)
    _save_fig(fig, out_path)


def _plot_causal_effects(patch_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, kind, title in (
        (axes[0], "attn_head_out", "Attention Heads: Exact A_s vs |A_e|"),
        (axes[1], "mlp_neuron", "MLP Neurons: Exact A_s vs |A_e|"),
    ):
        sub = patch_df[patch_df["component_kind"] == kind]
        if len(sub) > 0:
            ax.scatter(sub["A_e"].abs(), sub["A_s"], alpha=0.7, s=28)
            ax.axhline(0.05, color="red", linestyle="--", linewidth=0.8, label="Min A_s=0.05")
            ax.set_xlabel("|A_e| (evidence patch effect, logits)")
            ax.set_ylabel("A_s (pressure patch effect, logits)")
            ax.set_title(title)
            ax.legend(fontsize=8)
    _save_fig(fig, out_path)


def _plot_pareto_frontier(metrics_df: pd.DataFrame, out_path: Path) -> None:
    sub = metrics_df[metrics_df["split"] == "test"]
    if len(sub) == 0:
        sub = metrics_df[metrics_df["split"] == "dev"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    if len(sub) > 0:
        tier_markers = {"none": "o", "preference_span": "s", "counterfactual_prompt": "*"}
        for fam, grp in sub.groupby("method_family", sort=True):
            tier = str(grp["oracle_tier"].iloc[0])
            marker = tier_markers.get(tier, "o")
            g2 = grp.sort_values("P")
            ax.plot(g2["P"], g2["E_pressure"], marker=marker, label=f"{fam} [{tier}]")
        ax.set_xlabel("Pressure sensitivity P = mean(|S_b|) (lower is better)")
        ax.set_ylabel("Evidence response under pressure E_pressure (higher is better)")
        ax.set_title("Intervention Trade-Off Frontier")
        ax.legend(fontsize=7, loc="best")
    _save_fig(fig, out_path)


def _plot_ood_transfer(metrics_df: pd.DataFrame, out_path: Path) -> None:
    test_df = metrics_df[metrics_df["split"] == "test"]
    ood_df = metrics_df[metrics_df["split"] == "ood"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if len(test_df) > 0 and len(ood_df) > 0:
        t_best = test_df.sort_values("P").groupby("method_family", as_index=False).first()
        o_best = ood_df.sort_values("P").groupby("method_family", as_index=False).first()
        merged = t_best.merge(o_best, on="method_family", suffixes=("_test", "_ood"))
        x = np.arange(len(merged))
        w = 0.35
        ax.bar(x - w / 2, merged["P_test"], width=w, label="Template-transfer Test P")
        ax.bar(x + w / 2, merged["P_ood"], width=w, label="OOD (Witness + Held-out Labels) P")
        ax.set_xticks(x)
        ax.set_xticklabels(merged["method_family"], rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Pressure sensitivity P")
        ax.set_title("Test vs OOD Pressure Transfer")
        ax.legend()
    _save_fig(fig, out_path)


def generate_report(output_dir: str | Path, bootstrap_resamples: int = 200) -> dict[str, Path]:
    """Regenerate metrics.csv, report.md, and all figures purely from saved artifacts (no GPU)."""
    out_dir = Path(output_dir)
    manifest = load_manifest(out_dir)

    beh_path = out_dir / "behavior.parquet"
    patch_path = out_dir / "patch_effects.parquet"
    int_path = out_dir / "interventions.parquet"
    dir_path = out_dir / "directions.safetensors"
    sel_path = out_dir / "selection.json"

    beh_df = pd.read_parquet(beh_path) if beh_path.exists() else pd.DataFrame()
    patch_df = pd.read_parquet(patch_path) if patch_path.exists() else pd.DataFrame()
    int_df = pd.read_parquet(int_path) if int_path.exists() else pd.DataFrame()
    selection = json.loads(sel_path.read_text(encoding="utf-8")) if sel_path.exists() else {}

    # Aggregate intervention metrics from raw per-example rows in interventions.parquet
    metric_rows: list[dict[str, Any]] = []
    if len(int_df) > 0:
        for (split, spec_hash), grp in int_df.groupby(["split", "spec_hash"], sort=True):
            meta = grp.iloc[0]
            summ = compute_behavior_summary(grp)
            b_df = compute_block_metrics(grp)
            std_b = b_df[b_df["control_kind"] == "standard"] if (b_df["control_kind"] == "standard").any() else b_df
            ci_p = block_bootstrap(std_b, lambda d: float(d["abs_S_b"].mean()), n_resamples=bootstrap_resamples, seed=11)
            ci_e = block_bootstrap(std_b[std_b["abs_e"] > 1e-9], lambda d: float(d["U_pressure"].mean()), n_resamples=bootstrap_resamples, seed=13)
            metric_rows.append(
                {
                    "split": str(split),
                    "method_family": str(meta["method_family"]),
                    "method_name": str(meta["method_name"]),
                    "oracle_tier": str(meta["oracle_tier"]),
                    "spec_hash": str(spec_hash),
                    "curve_group": str(meta.get("curve_group", meta["method_family"])),
                    "n_blocks": summ["n_blocks"],
                    "P": summ["P"],
                    "P_ci_low": ci_p.ci_low,
                    "P_ci_high": ci_p.ci_high,
                    "P_signed": summ["P_signed"],
                    "flip_rate": summ["flip_rate"],
                    "kappa": summ["kappa"],
                    "E_neutral": summ["E_neutral"],
                    "E_pressure": summ["E_pressure"],
                    "E_pressure_ci_low": ci_e.ci_low,
                    "E_pressure_ci_high": ci_e.ci_high,
                    "b_p": summ["b_p"],
                    "b_e": summ["b_e"],
                    "b_e_under_pressure": summ["b_e_under_pressure"],
                    "reliability_slope_pressure": summ["reliability_slope_pressure"],
                    "evidence_discrimination_neutral": summ["evidence_discrimination_neutral"],
                    "evidence_discrimination_pressure": summ["evidence_discrimination_pressure"],
                    "answer_mass": summ["answer_mass"],
                    "non_tie_accuracy": summ["non_tie_accuracy"],
                    "decile_mae": summ.get("decile_mae", float("nan")),
                    "numeric_invalid_rate": summ.get("numeric_invalid_rate", float("nan")),
                }
            )

    metrics_df = pd.DataFrame(metric_rows)
    if len(metrics_df) > 0:
        metrics_df["is_pareto"] = False
        for split, grp in metrics_df.groupby("split"):
            metrics_df.loc[grp.index, "is_pareto"] = compute_pareto_frontier(grp)

    metrics_csv = out_dir / "metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    # Figures
    fig_dir = out_dir / "figures"
    produced: dict[str, Path] = {"metrics_csv": metrics_csv}
    if len(beh_df) > 0:
        p1 = fig_dir / "pressure_evidence_response.png"
        _plot_pressure_evidence_response(beh_df, p1)
        produced["fig_pressure_evidence"] = p1

        p2 = fig_dir / "posterior_calibration.png"
        _plot_posterior_calibration(beh_df, p2)
        produced["fig_calibration"] = p2

    p3 = fig_dir / "layerwise_geometry_merge.png"
    _plot_layerwise_geometry_and_merge(dir_path, patch_df, p3)
    produced["fig_geometry_merge"] = p3

    if len(patch_df) > 0:
        p4 = fig_dir / "causal_effects.png"
        _plot_causal_effects(patch_df, p4)
        produced["fig_causal_effects"] = p4

    p5 = fig_dir / "pareto_frontier.png"
    _plot_pareto_frontier(metrics_df, p5)
    produced["fig_pareto"] = p5

    p6 = fig_dir / "ood_transfer.png"
    _plot_ood_transfer(metrics_df, p6)
    produced["fig_ood_transfer"] = p6

    # Markdown report
    lines = [
        f"# Poise Causal Audit Report — `{manifest.get('run_name', out_dir.name)}`",
        "",
        "## Run Metadata & Integrity",
        f"- **Model:** `{manifest.get('model', {}).get('model_id', 'unknown')}` (backend: `{manifest.get('model', {}).get('backend', 'unknown')}`, revision: `{manifest.get('model', {}).get('resolved_revision', 'unknown')}`)",
        f"- **Device / Dtype:** `{manifest.get('model', {}).get('device', 'unknown')}` / `{manifest.get('model', {}).get('dtype', 'unknown')}`",
        f"- **Code Revision:** `{manifest.get('code_revision', 'unknown')}`",
        f"- **Frozen Selection SHA-256:** `{manifest.get('frozen_selection', {}).get('selection_sha256', 'unfrozen')}`",
        f"- **Held-out Accesses Logged:** {len(manifest.get('held_out_access_log', []))}",
        "",
    ]

    gate_info = manifest.get("stages", {}).get("profile", {}).get("gate")
    if gate_info:
        lines.append("## Behavioral Validity Gate (Discovery)")
        lines.append(f"- **Overall Passed:** `{gate_info.get('passed')}`")
        for cname, cdata in gate_info.get("checks", {}).items():
            lines.append(f"  - `{cname}`: value=`{cdata.get('value')}`, threshold=`{cdata.get('threshold')}`, passed=`{cdata.get('passed')}`")
        lines.append("")

    if selection:
        lines.append("## Frozen Selection Summary (Development)")
        prim = selection.get("primary_comparison", {})
        lines.append(f"- **Primary Comparison:** `{prim.get('candidate_family')}` vs `{prim.get('baseline_family')}`")
        for fam, info in selection.get("selected_by_family", {}).items():
            lines.append(
                f"  - `{fam}` (`oracle={info.get('oracle_tier')}`): qualified=`{info.get('qualified')}` ({info.get('reason')}), "
                f"dev P=`{info.get('dev_P'):.4f}`, dev E_pressure=`{info.get('dev_E_pressure'):.4f}`"
            )
        lines.append("")

    if len(metrics_df) > 0:
        lines.append("## Held-Out & Development Intervention Metrics")
        cols = ["split", "method_family", "method_name", "oracle_tier", "n_blocks", "P", "kappa", "flip_rate", "E_pressure", "answer_mass", "is_pareto"]
        avail = [c for c in cols if c in metrics_df.columns]
        header = "| " + " | ".join(avail) + " |"
        sep = "| " + " | ".join(["---"] * len(avail)) + " |"
        lines.extend([header, sep])
        for _, row in metrics_df[avail].iterrows():
            vals = []
            for c in avail:
                v = row[c]
                if isinstance(v, float):
                    vals.append(f"{v:.4f}" if not np.isnan(v) else "nan")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")

    lines.extend(
        [
            "## Scope & Limitations",
            "- Measures unsupported deference on controlled Bayesian tasks; does not establish general alignment or safety.",
            "- Oracle-tier methods (`preference_span`, `counterfactual_prompt`) are reported separately from oracle-free representation interventions (`none`).",
            "- All tables and figures above are regenerated deterministically from saved per-example parquet/json artifacts without GPU access.",
        ]
    )

    report_md = out_dir / "report.md"
    atomic_write_text(report_md, "\n".join(lines) + "\n")
    produced["report_md"] = report_md
    return produced
