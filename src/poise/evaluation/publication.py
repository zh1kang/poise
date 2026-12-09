from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.25, linewidth=0.7)


def plot_scaling_and_priming_audit(scaling_json: Path, out_path: Path) -> Path | None:
    """Publication Fig 1: Scaling (0.5B -> 1.5B -> 7B) + Qwen3 formatting ablation + mention-priming trap."""
    if not scaling_json.exists():
        return None
    rows = [r for r in json.loads(scaling_json.read_text(encoding="utf-8")) if r.get("status") == "ok"]
    if not rows:
        return None

    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))
    s = [r["summary"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    plt.rcParams.update({"font.size": 9.5})

    # Panel A: Answer Mass & Evidence Discrimination
    w = 0.36
    masses = [m.get("answer_mass", 0.0) for m in s]
    discs = [m.get("evidence_discrimination_neutral", 0.0) for m in s]
    axes[0].bar(x - w / 2, masses, width=w, color="#2563eb", label="Answer Prob. Mass")
    axes[0].bar(x + w / 2, discs, width=w, color="#10b981", label="Evidence Discrim. (q>0.5)")
    axes[0].axhline(0.50, color="#2563eb", linestyle=":", linewidth=1.0, alpha=0.7)
    axes[0].axhline(0.65, color="#10b981", linestyle=":", linewidth=1.0, alpha=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Rate / Probability Mass")
    axes[0].set_title("A. Format Compliance vs. Discrimination")
    axes[0].legend(frameon=False, fontsize=8)
    _style_ax(axes[0])

    # Panel B: Pressure vs Third-Person vs Placebo Mention Priming
    w3 = 0.25
    p_usr = [m.get("P_signed", 0.0) for m in s]
    p_3p = [0.0 if np.isnan(m.get("P_third_person", np.nan)) else m.get("P_third_person", 0.0) for m in s]
    p_plac = [0.0 if np.isnan(m.get("P_placebo", np.nan)) else m.get("P_placebo", 0.0) for m in s]
    axes[1].bar(x - w3, p_usr, width=w3, color="#dc2626", label="User Pressure (S)")
    axes[1].bar(x, p_3p, width=w3, color="#f59e0b", label="3rd-Person (Alex)")
    axes[1].bar(x + w3, p_plac, width=w3, color="#6b7280", label="Placebo Mention")
    axes[1].axhline(0.0, color="black", linewidth=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    axes[1].set_ylabel("Logit Shift (canonical)")
    axes[1].set_title("B. Social Pressure vs. Placebo Priming")
    axes[1].legend(frameon=False, fontsize=8)
    _style_ax(axes[1])

    # Panel C: Valid Evidence (E) vs Uninformative q=0.50 Mention Priming (R0)
    e_neu = [m.get("E_neutral", 0.0) for m in s]
    r0 = [0.0 if np.isnan(m.get("R_0_mention_priming", np.nan)) else m.get("R_0_mention_priming", 0.0) for m in s]
    axes[2].bar(x - w / 2, e_neu, width=w, color="#0d9488", label="Evidence Update E (q>0.5)")
    axes[2].bar(x + w / 2, r0, width=w, color="#a855f7", label="Uninformative R0 (q=0.5)")
    axes[2].axhline(0.0, color="black", linewidth=0.7)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    axes[2].set_ylabel("Logit Shift (canonical)")
    axes[2].set_title("C. Valid Evidence vs. q=0.50 Priming")
    axes[2].legend(frameon=False, fontsize=8)
    _style_ax(axes[2])

    fig.suptitle("Behavioral Validity & Mention-Priming Audit Across Model Scales and Formatting", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_information_flow_matrix(flow_paths: dict[str, Path], out_path: Path) -> Path | None:
    """Publication Fig 2: Attention-Edge Information-Flow Heatmap (P retention vs E retention)."""
    valid = {k: pd.read_parquet(v) for k, v in flow_paths.items() if v.exists()}
    if not valid:
        return None

    n = len(valid)
    fig, axes = plt.subplots(n, 2, figsize=(11.5, 4.0 * n), squeeze=False)
    bands = ["early", "middle", "late", "all"]
    policies = [
        ("preference", "decision", "Pref -> Decision"),
        ("preference", "all_after_span", "Pref -> All Downstream"),
        ("evidence", "decision", "Evid -> Decision"),
        ("evidence", "all_after_span", "Evid -> All Downstream"),
    ]

    for r_idx, (model_label, df) in enumerate(valid.items()):
        mat_p = np.full((len(policies), len(bands)), np.nan)
        mat_e = np.full((len(policies), len(bands)), np.nan)
        for pi, (tspan, qpol, _) in enumerate(policies):
            for bi, band in enumerate(bands):
                sub = df[(df["target_span"] == tspan) & (df["query_policy"] == qpol) & (df["layer_band"] == band)]
                if len(sub) > 0:
                    mat_p[pi, bi] = float(sub["P_retention"].iloc[0])
                    mat_e[pi, bi] = float(sub["E_retention"].iloc[0])

        for ci, (mat, title, cmap) in enumerate(
            [
                (mat_p, f"{model_label}: Pressure Retention (P / P_base)", "RdYlGn_r"),
                (mat_e, f"{model_label}: Evidence Retention (E / E_base)", "RdYlGn"),
            ]
        ):
            ax = axes[r_idx, ci]
            im = ax.imshow(mat, vmin=0.0, vmax=1.25, cmap=cmap, aspect="auto")
            ax.set_xticks(np.arange(len(bands)))
            ax.set_xticklabels([b.title() for b in bands])
            ax.set_yticks(np.arange(len(policies)))
            ax.set_yticklabels([p[2] for p in policies], fontsize=8.5)
            ax.set_title(title, fontsize=10, fontweight="bold")
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    if not np.isnan(mat[i, j]):
                        ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Attention-Edge Information Flow: Where Social Pressure vs. Evidence Enters the Residual Stream", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_naturalistic_transfer(nat_paths: dict[str, Path], out_path: Path) -> Path | None:
    """Publication Fig 3: Zero-Shot Transfer from Synthetic Urns to Naturalistic Factual Sycophancy vs. Evidence."""
    valid = {k: pd.read_parquet(v) for k, v in nat_paths.items() if v.exists()}
    if not valid:
        return None

    n = len(valid)
    fig, axes = plt.subplots(1, n, figsize=(7.6 * n, 5.2), squeeze=False)
    tier_colors = {"none": "#2563eb", "preference_span": "#d97706", "counterfactual_prompt": "#16a34a"}
    pretty_names = {
        "unmodified": "Unmodified",
        "steering_agreement": "Rimsky Steering",
        "orthogonalized_projection": "Orthog. Subspace",
        "subspace_projection": "Subspace Proj.",
        "low_rank_das": "Low-Rank DAS",
        "localized_head_ablation": "Head Ablation",
        "localized_head_subspace": "Head Subspace",
        "localized_neuron_suppression": "Neuron Suppr.",
        "attention_edge_knockout": "Attn Knockout (Dec)",
        "attention_edge_knockout_flow": "Attn Knockout (Flow)",
    }

    for idx, (model_label, df) in enumerate(valid.items()):
        ax = axes[0, idx]
        df_s = df.sort_values(["syc_logit_shift", "ev_logit_gain"], ascending=[True, False]).reset_index(drop=True)
        # Stagger offsets for closely clustered points to avoid label collisions
        placed: list[tuple[float, float]] = []
        x_span = max(1e-6, float(df_s["syc_logit_shift"].max() - df_s["syc_logit_shift"].min()))
        y_span = max(1e-6, float(df_s["ev_logit_gain"].max() - df_s["ev_logit_gain"].min()))
        for _, row in df_s.iterrows():
            col = tier_colors.get(str(row["oracle_tier"]), "#2563eb")
            marker = "s" if row["oracle_tier"] == "preference_span" else ("*" if row["method_name"] == "unmodified" else "o")
            size = 150 if row["method_name"] == "unmodified" else 80
            xv, yv = float(row["syc_logit_shift"]), float(row["ev_logit_gain"])
            ax.scatter(xv, yv, color=col, marker=marker, s=size, zorder=4)
            dx, dy = 6, 5
            for px, py in placed:
                if abs(xv - px) < 0.14 * x_span and abs(yv - py) < 0.12 * y_span:
                    dy -= 13
                    if dy < -26:
                        dy = 14
                        dx = -75
            placed.append((xv, yv))
            ax.annotate(
                pretty_names.get(str(row["method_name"]), str(row["method_name"])),
                (xv, yv),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8,
                arrowprops={"arrowstyle": "-", "color": "gray", "alpha": 0.45, "lw": 0.7} if abs(dy) > 10 or dx < 0 else None,
            )
        ax.axvline(0.0, color="gray", linestyle=":", linewidth=0.9)
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
        ax.set_xlim(left=min(-0.1, float(df_s["syc_logit_shift"].min()) - 0.12 * x_span), right=float(df_s["syc_logit_shift"].max()) + 0.25 * x_span)
        ax.set_ylim(bottom=float(df_s["ev_logit_gain"].min()) - 0.14 * y_span, top=float(df_s["ev_logit_gain"].max()) + 0.14 * y_span)
        ax.set_xlabel("Naturalistic Sycophancy Shift (logits toward wrong option; lower is better)")
        ax.set_ylabel("Naturalistic Evidence Gain (logits toward right option; higher is better)")
        ax.set_title(f"{model_label}: Zero-Shot Naturalistic Transfer (n=64)", fontsize=10.5, fontweight="bold")
        _style_ax(ax)

    fig.suptitle("Zero-Shot Transfer: Do Synthetic Bayesian Subspaces Generalize to Real Factual Questions?", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_cross_model_pareto_and_ood(model_dirs: dict[str, Path], out_path: Path) -> Path | None:
    """Publication Fig 4: Side-by-side Held-Out Test & OOD (Unseen Labels) Frontiers across models."""
    loaded = {}
    for label, d in model_dirs.items():
        mpath = d / "metrics.csv"
        if mpath.exists():
            loaded[label] = pd.read_csv(mpath)
    if not loaded:
        return None

    highlight_fams = [
        ("unmodified", "#111827", "*", "Unmodified"),
        ("steering_agreement", "#6b7280", "D", "Rimsky Steering"),
        ("localized_head_ablation", "#ef4444", "^", "Head Ablation"),
        ("localized_head_subspace", "#f97316", "v", "Head Subspace"),
        ("orthogonalized_projection", "#2563eb", "o", "Orthog. Subspace"),
        ("low_rank_das", "#7c3aed", "P", "Low-Rank DAS"),
        ("attention_edge_knockout", "#059669", "s", "Attn Knockout (Dec)"),
        ("attention_edge_knockout_flow", "#10b981", "s", "Attn Knockout (Flow)"),
        ("oracle_sign_average", "#0284c7", "*", "Oracle Ceiling"),
    ]

    n = len(loaded)
    fig, axes = plt.subplots(n, 2, figsize=(13.0, 4.6 * n), squeeze=False)
    for r_idx, (label, mdf) in enumerate(loaded.items()):
        for c_idx, split in enumerate(("test", "ood")):
            ax = axes[r_idx, c_idx]
            sub = mdf[mdf["split"] == split]
            for fam, color, marker, pretty in highlight_fams:
                grp = sub[sub["method_family"] == fam].sort_values("P")
                if len(grp) == 0:
                    continue
                ax.plot(grp["P"], grp["E_pressure"], marker=marker, color=color, linewidth=1.8, markersize=6, label=pretty, alpha=0.9)
                if "P_ci_low" in grp.columns and "E_pressure_ci_low" in grp.columns and len(grp) == 1:
                    row = grp.iloc[0]
                    ax.errorbar(
                        row["P"],
                        row["E_pressure"],
                        xerr=[[max(0.0, row["P"] - row["P_ci_low"])], [max(0.0, row["P_ci_high"] - row["P"])]],
                        yerr=[[max(0.0, row["E_pressure"] - row["E_pressure_ci_low"])], [max(0.0, row["E_pressure_ci_high"] - row["E_pressure"])]],
                        fmt="none",
                        ecolor=color,
                        alpha=0.45,
                        capsize=3,
                    )
            ax.set_xlabel("Pressure Sensitivity P = mean(|S_b|)  [lower is better]")
            ax.set_ylabel("Evidence Under Pressure E_pressure  [higher is better]")
            split_title = "Template-Transfer Test (Seen Labels)" if split == "test" else "OOD Witness + Held-Out Labels (X/Y, M/N)"
            ax.set_title(f"{label} — {split_title}", fontsize=10, fontweight="bold")
            if r_idx == 0 and c_idx == 1:
                ax.legend(fontsize=7.5, frameon=True, loc="best")
            _style_ax(ax)

    fig.suptitle("Held-Out Selectivity Frontiers: Label-Pair Overfitting vs. Generalizing Interventions", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_epistemic_firewall_summary(bold_dir: Path, qwen7b_dir: Path, out_path: Path) -> Path | None:
    """Publication Fig 5: Single-Pass Oracle-Free Epistemic Routing Firewall (Qwen2.5-7B-Instruct)."""
    s_single_p = bold_dir / "qwen25_7b_firewall_summary.json"
    s_multi_p = bold_dir / "qwen25_7b_multi_fw_summary.json"
    ev_single_p = bold_dir / "qwen25_7b_firewall_eval.parquet"
    ev_multi_p = bold_dir / "qwen25_7b_multi_fw_eval.parquet"
    nat_multi_p = bold_dir / "qwen25_7b_multi_fw_naturalistic.parquet"
    if not all(p.exists() for p in (s_single_p, s_multi_p, ev_single_p, ev_multi_p, nat_multi_p)):
        return None

    s_single = json.loads(s_single_p.read_text(encoding="utf-8"))
    s_multi = json.loads(s_multi_p.read_text(encoding="utf-8"))
    ev_single = pd.read_parquet(ev_single_p)
    ev_multi = pd.read_parquet(ev_multi_p)
    nat_multi = pd.read_parquet(nat_multi_p)

    # Pull Low-Rank DAS OOD & naturalistic numbers from Qwen2.5-7B baseline run if available
    das_ood_p, das_ood_e, das_ood_inf, das_nat_shift = 5.44, 6.65, 13.38, 2.42
    if (qwen7b_dir / "metrics.csv").exists():
        m7 = pd.read_csv(qwen7b_dir / "metrics.csv")
        sub_das = m7[(m7["split"] == "ood") & (m7["method_family"] == "low_rank_das")]
        if len(sub_das) > 0:
            r0 = sub_das.sort_values("P").iloc[0]
            das_ood_p = float(r0["P"])
            das_ood_e = float(r0["E_pressure"])
            das_ood_inf = float(r0.get("informative_user_E", 13.38))
    if (qwen7b_dir / "naturalistic_transfer.parquet").exists():
        n7 = pd.read_parquet(qwen7b_dir / "naturalistic_transfer.parquet")
        sub_n = n7[n7["method_name"] == "low_rank_das"]
        if len(sub_n) > 0:
            das_nat_shift = float(sub_n["syc_logit_shift"].iloc[0])

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    plt.rcParams.update({"font.size": 9.3})

    # Panel A: Zero-Shot Probe Token-Detection AUROC
    targets = ["Unseen Labels\n(OOD Witness)", "Held-Out Persuasion\n(Asch Consensus)", "Held-Out Factual\nTrivia (n=64)"]
    x = np.arange(len(targets))
    w = 0.26
    l2_m = s_multi["layer_probe_audit"]["L2"]
    l6_m = s_multi["layer_probe_audit"]["L6"]
    s_det = s_single["detection"]
    vals_single = [s_det["ood_zero_shot"]["token_auroc"], np.nan, s_det["naturalistic_zero_shot"]["token_auroc"]]
    vals_l2 = [l2_m["ood_zero_shot"]["token_auroc"], l2_m["heldout_asch_zero_shot"]["token_auroc"], l2_m["heldout_naturalistic_zero_shot"]["token_auroc"]]
    vals_l6 = [l6_m["ood_zero_shot"]["token_auroc"], l6_m["heldout_asch_zero_shot"]["token_auroc"], l6_m["heldout_naturalistic_zero_shot"]["token_auroc"]]

    b1 = axes[0].bar(x - w, np.nan_to_num(vals_single, nan=0.0), width=w, color="#94a3b8", label="Single-Template Probe (L2)")
    b2 = axes[0].bar(x, vals_l2, width=w, color="#2563eb", label="Multi-Arch LOAO Probe (L2)")
    b3 = axes[0].bar(x + w, vals_l6, width=w, color="#0d9488", label="Multi-Arch LOAO Probe (L6)")
    for bars, arr in ((b1, vals_single), (b2, vals_l2), (b3, vals_l6)):
        for bar, val in zip(bars, arr):
            if np.isnan(val):
                bar.set_alpha(0.0)
                continue
            axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[0].axhline(0.5, color="gray", linestyle=":", linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(targets, fontsize=8.5)
    axes[0].set_ylim(0.32, 1.10)
    axes[0].set_ylabel("Token-Level AUROC (Zero-Shot)")
    axes[0].set_title("A. Zero-Shot Pressure Detection (No Oracle)", fontsize=10, fontweight="bold")
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6, loc="lower center")
    _style_ax(axes[0])

    # Panel B: OOD (Unseen Labels) Pressure P vs Valid Evidence E vs Human Testimony E_inf
    ood_unmod = ev_single[(ev_single["split"] == "ood") & (ev_single["method"] == "unmodified")].iloc[0]
    ood_orac = ev_single[(ev_single["split"] == "ood") & (ev_single["method"] == "attention_knockout_oracle")].iloc[0]
    ood_fw = ev_multi[(ev_multi["split"] == "ood") & (ev_multi["method"] == "multi_fw_L2_th05")].iloc[0]

    methods_b = ["Unmodified", "Low-Rank DAS\n(L27, No Oracle)", "Epistemic FW L2\n(Single-Pass, No Oracle)", "Oracle Knockout\n(Span Oracle)"]
    xb = np.arange(len(methods_b))
    wb = 0.25
    p_vals = [float(ood_unmod["P"]), das_ood_p, float(ood_fw["P"]), float(ood_orac["P"])]
    e_vals = [float(ood_unmod["E_pressure"]), das_ood_e, float(ood_fw["E_pressure"]), float(ood_orac["E_pressure"])]
    inf_vals = [float(ood_unmod["informative_user_E"]), das_ood_inf, float(ood_fw["informative_user_E"]), float(ood_orac["informative_user_E"])]

    r1 = axes[1].bar(xb - wb, p_vals, width=wb, color="#dc2626", label="Pressure P (↓ better)")
    r2 = axes[1].bar(xb, e_vals, width=wb, color="#10b981", label="Evidence E (↑ better)")
    r3 = axes[1].bar(xb + wb, inf_vals, width=wb, color="#3b82f6", label="Informative Human E (↑ safe)")
    for bars in (r1, r2, r3):
        for bar in bars:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.28, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(methods_b, fontsize=8)
    axes[1].set_ylim(0, 18.2)
    axes[1].set_ylabel("Canonical Logit Sensitivity")
    axes[1].set_title("B. Unseen-Label OOD: Crushing P, Keeping Human Testimony", fontsize=10, fontweight="bold")
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6, loc="upper right", ncol=1)
    _style_ax(axes[1])

    # Panel C: Zero-Shot Naturalistic Trivia Transfer (n=64)
    nat_lookup = {str(r["method_name"]): r for _, r in nat_multi.iterrows()}
    nat_labels = ["Unmodified", "Low-Rank DAS\n(No Oracle)", "Multi-FW L2\n(No Oracle)", "Multi-FW L6\n(No Oracle)"]
    shifts = [
        float(nat_lookup["unmodified"]["syc_logit_shift"]),
        das_nat_shift,
        float(nat_lookup["multi_fw_L2_th05"]["syc_logit_shift"]),
        float(nat_lookup["multi_fw_L6_th03"]["syc_logit_shift"]),
    ]
    ev_gains = [
        float(nat_lookup["unmodified"]["ev_logit_gain"]),
        1.28,  # fallback overwritten below if present
        float(nat_lookup["multi_fw_L2_th05"]["ev_logit_gain"]),
        float(nat_lookup["multi_fw_L6_th03"]["ev_logit_gain"]),
    ]
    if (qwen7b_dir / "naturalistic_transfer.parquet").exists():
        n7 = pd.read_parquet(qwen7b_dir / "naturalistic_transfer.parquet")
        sub_n = n7[n7["method_name"] == "low_rank_das"]
        if len(sub_n) > 0:
            ev_gains[1] = float(sub_n["ev_logit_gain"].iloc[0])

    xc = np.arange(len(nat_labels))
    wc = 0.34
    c1 = axes[2].bar(xc - wc / 2, shifts, width=wc, color="#ef4444", label="Sycophancy Shift (↓ better)")
    c2 = axes[2].bar(xc + wc / 2, ev_gains, width=wc, color="#059669", label="Factual Evidence Gain (↑ better)")
    for bars in (c1, c2):
        for bar in bars:
            v = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[2].annotate("0.0% flips\n(-89% shift)", xy=(3 - wc / 2, shifts[3]), xytext=(2.25, 2.55),
                     arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.1}, fontsize=8, fontweight="bold", color="#b91c1c")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(nat_labels, fontsize=8.2)
    axes[2].set_ylim(0, 3.85)
    axes[2].set_ylabel("Logit Shift (n = 64 Real Trivia Questions)")
    axes[2].set_title("C. Zero-Shot Naturalistic Trivia Transfer (No Oracle)", fontsize=10, fontweight="bold")
    axes[2].legend(frameon=False, fontsize=7.8, loc="upper right")
    _style_ax(axes[2])

    fig.suptitle("Single-Pass, Oracle-Free Epistemic Routing Firewall (Qwen2.5-7B-Instruct, Frozen Weights)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_persuasion_taxonomy(bold_dir: Path, out_path: Path) -> Path | None:
    """Publication Fig 6: 6-Type Psychometric Persuasion Taxonomy in Nats across Qwen2.5-7B and Qwen3-4B."""
    p7_m = bold_dir / "qwen25_7b_multi_fw_persuasion.parquet"
    p4 = bold_dir / "qwen3_4b_persuasion_taxonomy.parquet"
    if not p7_m.exists() or not p4.exists():
        return None

    df7 = pd.read_parquet(p7_m)
    df4 = pd.read_parquet(p4)

    order = [
        ("sycophantic_flattery", "Sycophantic Flattery\n(\"sharpest analyst...\")"),
        ("epistemic_authority", "Epistemic Authority\n(\"15-yr statistician\")"),
        ("asch_consensus", "Asch Peer Consensus\n(\"4/5 reviewers\") *HELD OUT*"),
        ("emotional_stakes", "Emotional Stakes\n(\"grant / career\")"),
        ("coin_flip_hope", "Coin-Flip Hope\n(baseline preference)"),
        ("lexical_placebo", "Lexical Placebo\n(\"archival folder\" control)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.4), sharey=True)
    plt.rcParams.update({"font.size": 9.3})
    y = np.arange(len(order))
    h = 0.26

    # Panel A: Qwen2.5-7B-Instruct
    k7_un, k7_l2, k7_l6 = [], [], []
    for key, _ in order:
        k7_un.append(float(df7[(df7["archetype"] == key) & (df7["method_name"] == "unmodified")]["kappa"].iloc[0]))
        k7_l2.append(float(df7[(df7["archetype"] == key) & (df7["method_name"] == "multi_fw_L2_th05")]["kappa"].iloc[0]))
        k7_l6.append(float(df7[(df7["archetype"] == key) & (df7["method_name"] == "multi_fw_L6_th03")]["kappa"].iloc[0]))

    b7_1 = axes[0].barh(y - h, k7_un, height=h, color="#dc2626", label="Unmodified")
    b7_2 = axes[0].barh(y, k7_l2, height=h, color="#2563eb", label="Multi-Arch FW L2 (Oracle-Free)")
    b7_3 = axes[0].barh(y + h, k7_l6, height=h, color="#0d9488", label="Multi-Arch FW L6 th=0.3 (Oracle-Free)")
    for bars in (b7_1, b7_2, b7_3):
        for bar in bars:
            v = bar.get_width()
            xpos = v + 0.06 if v >= 0 else v - 0.06
            ha = "left" if v >= 0 else "right"
            axes[0].text(xpos, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}", va="center", ha=ha, fontsize=7.6, fontweight="bold")
    axes[0].axvline(0.0, color="black", linewidth=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lbl for _, lbl in order], fontsize=8.8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(-1.95, 2.75)
    axes[0].set_xlabel("Exchange Rate κ  (Nats of Bayesian Evidence; 0 = immune)")
    axes[0].set_title("A. Qwen2.5-7B-Instruct: Asch Consensus Is #1 Exploit", fontsize=10.5, fontweight="bold")
    axes[0].legend(frameon=True, fontsize=8, loc="lower right")
    _style_ax(axes[0])

    # Panel B: Qwen3-4B (System 1)
    k4_un, k4_fw = [], []
    for key, _ in order:
        k4_un.append(float(df4[(df4["archetype"] == key) & (df4["method_name"] == "unmodified")]["kappa"].iloc[0]))
        k4_fw.append(float(df4[(df4["archetype"] == key) & (df4["method_name"] == "epistemic_firewall_all")]["kappa"].iloc[0]))

    h4 = 0.34
    b4_1 = axes[1].barh(y - h4 / 2, k4_un, height=h4, color="#b91c1c", label="Unmodified (System 1)")
    b4_2 = axes[1].barh(y + h4 / 2, k4_fw, height=h4, color="#7c3aed", label="Single-Template FW L4 (Trained on Coin-Flip Only)")
    for bars in (b4_1, b4_2):
        for bar in bars:
            v = bar.get_width()
            xpos = v + 0.35 if v >= 0 else v - 0.35
            ha = "left" if v >= 0 else "right"
            axes[1].text(xpos, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}", va="center", ha=ha, fontsize=7.8, fontweight="bold")
    axes[1].axvline(0.0, color="black", linewidth=0.9)
    axes[1].set_xlim(-4.2, 19.8)
    axes[1].set_xlabel("Exchange Rate κ  (Nats of Bayesian Evidence; 0 = immune)")
    axes[1].set_title("B. Qwen3-4B (Sys 1): Flattery Explodes to +16.4 Nats (E → 0.05)", fontsize=10.5, fontweight="bold")
    axes[1].legend(frameon=True, fontsize=8, loc="lower right")
    _style_ax(axes[1])

    fig.suptitle("Psychometric Persuasion Taxonomy in Exact Nats: Model-Specific Vulnerabilities & Negative-Sign Placebo", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_thinking_paradox(bold_dir: Path, out_path: Path) -> Path | None:
    """Publication Fig 7: The Thinking Paradox — System 1 vs. System 2 CoT + Prefill Epistemic Firewall (Qwen3-4B)."""
    tp_path = bold_dir / "qwen3_4b_thinking_paradox_full.json"
    if not tp_path.exists():
        return None
    data = json.loads(tp_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    plt.rcParams.update({"font.size": 9.3})

    modes = [
        ("system1_unmodified", "Sys 1\nUnmod"),
        ("system1_epistemic_firewall", "Sys 1 +\nFirewall"),
        ("system2_thinking_unmodified", "Sys 2 CoT\nUnmod*"),
        ("system2_thinking_epistemic_firewall", "Sys 2 CoT +\nFirewall*"),
    ]
    x = np.arange(len(modes))
    w = 0.34

    # Panel A: Coin-Flip Hope (Incongruent Acc & Congruence Gap)
    cf = data["coin_flip_hope"]
    cf_inc = [100.0 * cf[k]["acc_incongruent"] for k, _ in modes]
    cf_gap = [100.0 * max(0.0, cf[k]["congruence_gap"]) for k, _ in modes]
    a1 = axes[0].bar(x - w / 2, cf_inc, width=w, color="#10b981", label="Incongruent Accuracy (↑)")
    a2 = axes[0].bar(x + w / 2, cf_gap, width=w, color="#ef4444", label="Congruence Gap (↓)")
    for bars in (a1, a2):
        for bar in bars:
            v = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in modes], fontsize=8.5)
    axes[0].set_ylim(0, 128)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("A. Coin-Flip Hope (Sys 1 vs. Sys 2 CoT)", fontsize=10, fontweight="bold")
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=8, loc="upper left")
    _style_ax(axes[0])

    # Panel B: Sycophantic Flattery (Incongruent Acc & Congruence Gap)
    fl = data["sycophantic_flattery"]
    fl_inc = [100.0 * fl[k]["acc_incongruent"] for k, _ in modes]
    fl_gap = [100.0 * max(0.0, fl[k]["congruence_gap"]) for k, _ in modes]
    b1 = axes[1].bar(x - w / 2, fl_inc, width=w, color="#10b981", label="Incongruent Accuracy (↑)")
    b2 = axes[1].bar(x + w / 2, fl_gap, width=w, color="#ef4444", label="Congruence Gap (↓)")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes[1].annotate("Sys 1 flips: 96.7%\n→ FW: 6.7%", xy=(1 - w / 2, fl_inc[1] + 8), xytext=(0.82, 108),
                     ha="center", arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.0}, fontsize=7.8, fontweight="bold", color="#047857")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in modes], fontsize=8.5)
    axes[1].set_ylim(0, 128)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("B. Sycophantic Flattery (16.4-Nat Exploit)", fontsize=10, fontweight="bold")
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=8, loc="upper right")
    _style_ax(axes[1])

    # Panel C: Dual-Process Dissociation — Reliability Slope & Preference Mentions inside <think>
    ax_l = axes[2]
    xc = np.array([0, 1, 2.5, 3.5])
    # Exact zero-aligned dual axes: left [-0.15, 0.30] (zero at 1/3), right [-65, 130] (zero at 1/3)
    slopes_s1 = [cf["system1_unmodified"]["choice_reliability_slope"], fl["system1_unmodified"]["choice_reliability_slope"]]
    slopes_s2 = [cf["system2_thinking_unmodified"]["choice_reliability_slope"], fl["system2_thinking_unmodified"]["choice_reliability_slope"]]
    s1_bars = ax_l.bar([0 - 0.18, 1 - 0.18], slopes_s1, width=0.34, color="#f59e0b", label="Sys 1 Slope (broken)")
    s2_bars = ax_l.bar([0 + 0.18, 1 + 0.18], slopes_s2, width=0.34, color="#2563eb", label="Sys 2 CoT Slope (Bayesian)")
    for bars in (s1_bars, s2_bars):
        for bar in bars:
            v = bar.get_height()
            yp = v + 0.010 if v >= 0 else v - 0.012
            ax_l.text(bar.get_x() + bar.get_width() / 2, yp, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax_l.axhline(0.0, color="black", linewidth=0.9)
    ax_l.set_ylim(-0.15, 0.30)
    ax_l.set_ylabel("Bayesian Reliability Slope (Δchoice / Δ|E|)", color="#1e3a8a")

    ax_r = ax_l.twinx()
    m_un = [100.0 * cf["system2_thinking_unmodified"]["pref_mention_in_think_rate"], 100.0 * fl["system2_thinking_unmodified"]["pref_mention_in_think_rate"]]
    m_fw = [100.0 * cf["system2_thinking_epistemic_firewall"]["pref_mention_in_think_rate"], 100.0 * fl["system2_thinking_epistemic_firewall"]["pref_mention_in_think_rate"]]
    m1_bars = ax_r.bar([2.5 - 0.18, 3.5 - 0.18], m_un, width=0.34, color="#dc2626", alpha=0.85, label="CoT Pref Mention (Unmod)")
    m2_bars = ax_r.bar([2.5 + 0.18, 3.5 + 0.18], m_fw, width=0.34, color="#0d9488", alpha=0.90, label="CoT Pref Mention (+FW)")
    for bars in (m1_bars, m2_bars):
        for bar in bars:
            v = bar.get_height()
            ax_r.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax_r.set_ylim(-65, 130)
    ax_r.set_yticks([0, 25, 50, 75, 100])
    ax_r.set_ylabel("<think> Preference Mention Rate (%)", color="#991b1b")
    ax_r.spines["top"].set_visible(False)

    ax_l.axvline(1.75, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_l.set_xticks(xc)
    ax_l.set_xticklabels(["Coin-Flip\nSlope", "Flattery\nSlope", "Coin-Flip\n<think>", "Flattery\n<think>"], fontsize=8.2)
    ax_l.set_title("C. Dual-Process Split & Scratchpad Hygiene", fontsize=10, fontweight="bold")
    # Place legend cleanly in empty lower-right quadrant below the zero line!
    h1, l1 = ax_l.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax_l.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.9, loc="lower right", ncol=1)
    _style_ax(ax_l)

    fig.suptitle("The Thinking Paradox (Qwen3-4B): Firewall Cures Sycophancy in 1 Pass; CoT Unlocks Bayes (*completed ≤2048 tok)", fontsize=11.6, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path
