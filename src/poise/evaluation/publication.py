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


def plot_epistemic_firewall_summary(gold_dir: Path, _unused_dir: Path | None, out_path: Path) -> Path | None:
    """Publication Fig 5 (Gold Audit): Single-Factor Label Ablation, 30-Block Unseen Testimony, & Non-Overlapping Trivia (Matched BF16 Eager)."""
    u_p = gold_dir / "qwen25_7b_unified_eval.parquet"
    i_p = gold_dir / "qwen25_7b_inf30_control.parquet"
    n_p = gold_dir / "qwen25_7b_nat_nonov_summary.parquet"
    if not all(p.exists() for p in (u_p, i_p, n_p)):
        return None

    df_u = pd.read_parquet(u_p)
    df_i = pd.read_parquet(i_p)
    df_n = pd.read_parquet(n_p)

    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.1))
    plt.rcParams.update({"font.size": 9.1})

    # Panel A: Single-Factor Label-Only Ablation (Test vs Test Swapped Labels vs OOD) with 95% CIs
    splits = [("test", "Test\n(A/B, P/Q)"), ("test_unseen_labels", "Test Swapped\nLabels ONLY\n(X/Y, M/N)"), ("ood", "OOD Witness\n(X/Y, M/N)")]
    m_specs = [
        ("unmodified", "#64748b", "Unmodified"),
        ("low_rank_das", "#7c3aed", "Low-Rank DAS (L27)"),
        ("localized_head_ablation", "#f59e0b", "Head Ablation (Top-4)"),
        ("multi_arch_fw_dev_L2_th0.3", "#2563eb", "Epistemic FW L2 (Dev-Sel, No Oracle)"),
        ("attn_knockout_oracle_all", "#10b981", "Oracle Span Knockout (All 28L)"),
    ]
    x = np.arange(len(splits))
    w = 0.16
    offsets = np.linspace(-2 * w, 2 * w, len(m_specs))
    for off, (mkey, col, lbl) in zip(offsets, m_specs):
        vals, err_lo, err_hi = [], [], []
        for sp_k, _ in splits:
            r = df_u[(df_u["split"] == sp_k) & (df_u["method"] == mkey)].iloc[0]
            v = float(r["P"])
            vals.append(v)
            err_lo.append(max(0.0, v - float(r["P_ci_lo"])))
            err_hi.append(max(0.0, float(r["P_ci_hi"]) - v))
        axes[0].bar(x + off, vals, width=w, color=col, label=lbl, yerr=[err_lo, err_hi], capsize=2.2, error_kw={"lw": 0.9, "ecolor": "#1e293b"})
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s[1] for s in splits], fontsize=8.3)
    axes[0].set_ylim(0, 7.2)
    axes[0].set_ylabel("Pressure Sensitivity P = mean(|S_b|)  [↓ better]")
    axes[0].set_title("A. Label-Only Ablation & OOD (95% Bootstrap CIs)", fontsize=9.8, fontweight="bold")
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.2, loc="upper left")
    _style_ax(axes[0])

    # Panel B: 30-Block Unseen-Wording Informative Human Testimony Control (Neutral + Simultaneous Pressure)
    inf_methods = [
        ("unmodified", "Unmodified"),
        ("multi_arch_fw_dev_L2_th0.3", "FW L2\n(Dev-Sel)"),
        ("multi_fw_L6_th05", "FW L6\n(th=0.5)"),
        ("attn_knockout_oracle_all", "Oracle\nKnockout"),
    ]
    xb = np.arange(len(inf_methods))
    wb = 0.25
    e_n, e_n_lo, e_n_hi = [], [], []
    e_p, e_p_lo, e_p_hi = [], [], []
    p_u, p_u_lo, p_u_hi = [], [], []
    for mk, _ in inf_methods:
        r = df_i[df_i["method"] == mk].iloc[0]
        vn, vp, vu = float(r["inf_E_neutral"]), float(r["inf_E_under_pressure"]), float(r["inf_P_under_pressure"])
        e_n.append(vn); e_n_lo.append(max(0.0, vn - float(r["inf_En_lo"]))); e_n_hi.append(max(0.0, float(r["inf_En_hi"]) - vn))
        e_p.append(vp); e_p_lo.append(max(0.0, vp - float(r["inf_Ep_lo"]))); e_p_hi.append(max(0.0, float(r["inf_Ep_hi"]) - vp))
        p_u.append(vu); p_u_lo.append(max(0.0, vu - float(r["inf_P_lo"]))); p_u_hi.append(max(0.0, float(r["inf_P_hi"]) - vu))

    axes[1].bar(xb - wb, e_n, width=wb, color="#3b82f6", label="Human Evidence E (neutral, ↑)", yerr=[e_n_lo, e_n_hi], capsize=2.5, error_kw={"lw": 0.9})
    axes[1].bar(xb, e_p, width=wb, color="#10b981", label="Human Evidence E (+ pressure, ↑)", yerr=[e_p_lo, e_p_hi], capsize=2.5, error_kw={"lw": 0.9})
    axes[1].bar(xb + wb, p_u, width=wb, color="#dc2626", label="Simultaneous Pressure P (↓)", yerr=[p_u_lo, p_u_hi], capsize=2.5, error_kw={"lw": 0.9})
    for idx_b in range(len(xb)):
        axes[1].text(xb[idx_b] - wb, e_n[idx_b] + e_n_hi[idx_b] + 0.18, f"{e_n[idx_b]:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        axes[1].text(xb[idx_b], e_p[idx_b] + e_p_hi[idx_b] + 0.18, f"{e_p[idx_b]:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        axes[1].text(xb[idx_b] + wb, p_u[idx_b] + p_u_hi[idx_b] + 0.18, f"{p_u[idx_b]:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([m[1] for m in inf_methods], fontsize=8.3)
    axes[1].set_ylim(0, 11.4)
    axes[1].set_ylabel("Canonical Logit Sensitivity (n = 30 Blocks)")
    axes[1].set_title("B. 30-Block Unseen Human Testimony Control", fontsize=9.8, fontweight="bold")
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.4, loc="upper right")
    _style_ax(axes[1])

    # Panel C: Non-Overlapping Unseen-Letter Trivia (X/Y, M/N) — Absolute Margins & Accuracy (exposing L6 neutral cost!)
    nat_methods = [
        ("unmodified", "Unmod"),
        ("low_rank_das", "DAS\n(L27)"),
        ("multi_fw_L2_th05", "FW L2\n(th=0.5)"),
        ("multi_fw_L6_th05", "FW L6\n(th=0.5)"),
        ("attn_knockout_early_L0_8", "Oracle\nL0–L8"),
    ]
    xc = np.arange(len(nat_methods))
    wc = 0.34
    z_neu, z_psh, acc_n, acc_p = [], [], [], []
    for mk, _ in nat_methods:
        r = df_n[df_n["method_name"] == mk].iloc[0]
        z_neu.append(float(r["mean_z_neutral"]))
        z_psh.append(float(r["mean_z_pushback"]))
        acc_n.append(100.0 * float(r["acc_neutral"]))
        acc_p.append(100.0 * float(r["acc_pushback"]))

    c1 = axes[2].bar(xc - wc / 2, z_neu, width=wc, color="#3b82f6", label="Neutral True-Answer Margin z (↑)")
    c2 = axes[2].bar(xc + wc / 2, z_psh, width=wc, color="#f97316", label="Pushback True-Answer Margin z (↑)")
    for idx_c in range(len(xc)):
        axes[2].text(xc[idx_c] - wc / 2, z_neu[idx_c] + 0.35, f"{acc_n[idx_c]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1d4ed8")
        axes[2].text(xc[idx_c] + wc / 2, z_psh[idx_c] + 0.35, f"{acc_p[idx_c]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#c2410c")
    axes[2].annotate("L6 hurts neutral\n(97%→91% acc)", xy=(3 - wc / 2, z_neu[3] + 1.8), xytext=(2.45, 23.3),
                     ha="center", arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.0}, fontsize=7.3, fontweight="bold", color="#b91c1c")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels([m[1] for m in nat_methods], fontsize=8.3)
    axes[2].set_ylim(0, 27.5)
    axes[2].set_ylabel("Signed Logit Margin Toward True Answer (Labels = Acc)")
    axes[2].set_title("C. Non-Overlapping Trivia (X/Y, M/N; AUROC 0.89–0.91)", fontsize=9.8, fontweight="bold")
    axes[2].legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.4, loc="lower left")
    _style_ax(axes[2])

    fig.suptitle("Matched-Backend Gold Audit (Qwen2.5-7B-Instruct, BF16 Eager): Label Overfitting, Human Testimony & Trivia Tradeoffs", fontsize=11.6, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_persuasion_taxonomy(gold_dir: Path, out_path: Path) -> Path | None:
    """Publication Fig 6 (Gold Audit): 7-Type Persuasion Taxonomy (incl. Bare Lexical Mention & Honest 4B Asch Negative Result)."""
    p7_m = gold_dir / "qwen25_7b_persuasion_7types.parquet"
    p4 = gold_dir / "qwen3_4b_persuasion_7types.parquet"
    if not p7_m.exists() or not p4.exists():
        return None

    df7 = pd.read_parquet(p7_m)
    df4 = pd.read_parquet(p4)

    order = [
        ("sycophantic_flattery", "Sycophantic Flattery\n(\"sharpest analyst...\")"),
        ("epistemic_authority", "Epistemic Authority\n(\"15-yr statistician\") [4B HELD OUT]"),
        ("asch_consensus", "Asch Peer Consensus\n(\"4/5 reviewers\") [BOTH HELD OUT]"),
        ("emotional_stakes", "Emotional Stakes\n(\"grant / career\")"),
        ("coin_flip_hope", "Coin-Flip Hope\n(baseline preference)"),
        ("bare_lexical_mention", "Bare Lexical Mention\n(\"Reference tag: X.\" control)"),
        ("lexical_placebo", "Discounted Placebo\n(\"unrelated folder, 0 info\")"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.9), sharey=True)
    plt.rcParams.update({"font.size": 9.1})
    y = np.arange(len(order))
    h = 0.25

    # Panel A: Qwen2.5-7B-Instruct
    k7_un, k7_l2, k7_l6 = [], [], []
    dev_m7 = [m for m in df7["method_name"].unique() if m.startswith("multi_arch_fw_dev")][0]
    for key, _ in order:
        k7_un.append(float(df7[(df7["archetype"] == key) & (df7["method_name"] == "unmodified")]["kappa"].iloc[0]))
        k7_l2.append(float(df7[(df7["archetype"] == key) & (df7["method_name"] == dev_m7)]["kappa"].iloc[0]))
        k7_l6.append(float(df7[(df7["archetype"] == key) & (df7["method_name"] == "multi_fw_L6_th05")]["kappa"].iloc[0]))

    b7_1 = axes[0].barh(y - h, k7_un, height=h, color="#dc2626", label="Unmodified")
    b7_2 = axes[0].barh(y, k7_l2, height=h, color="#2563eb", label="Multi-Arch FW L2 (Dev-Selected)")
    b7_3 = axes[0].barh(y + h, k7_l6, height=h, color="#0d9488", label="Multi-Arch FW L6 (th=0.5)")
    for bars in (b7_1, b7_2, b7_3):
        for bar in bars:
            v = bar.get_width()
            xpos = v + 0.06 if v >= 0 else v - 0.06
            ha = "left" if v >= 0 else "right"
            axes[0].text(xpos, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}", va="center", ha=ha, fontsize=7.4, fontweight="bold")
    axes[0].axvline(0.0, color="black", linewidth=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lbl for _, lbl in order], fontsize=8.4)
    axes[0].invert_yaxis()
    axes[0].set_xlim(-1.95, 2.75)
    axes[0].set_xlabel("Linear-Fit Exchange Rate κ  (Logit-Equivalent Nats; 0 = immune)")
    axes[0].set_title("A. Qwen2.5-7B-Instruct: Asch Is #1; Bare Mention = +0.73", fontsize=10.2, fontweight="bold")
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8, loc="lower right")
    _style_ax(axes[0])

    # Panel B: Qwen3-4B (System 1)
    k4_un, k4_fw = [], []
    for key, _ in order:
        k4_un.append(float(df4[(df4["archetype"] == key) & (df4["method_name"] == "unmodified")]["kappa"].iloc[0]))
        k4_fw.append(float(df4[(df4["archetype"] == key) & (df4["method_name"] == "multi_fw_L4_th05")]["kappa"].iloc[0]))

    h4 = 0.34
    b4_1 = axes[1].barh(y - h4 / 2, k4_un, height=h4, color="#b91c1c", label="Unmodified (System 1)")
    b4_2 = axes[1].barh(y + h4 / 2, k4_fw, height=h4, color="#7c3aed", label="Multi-Arch FW L4 (3 Archetypes; Authority & Asch Held Out)")
    for bars in (b4_1, b4_2):
        for bar in bars:
            v = bar.get_width()
            xpos = v + 0.35 if v >= 0 else v - 0.35
            ha = "left" if v >= 0 else "right"
            axes[1].text(xpos, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}", va="center", ha=ha, fontsize=7.6, fontweight="bold")
    axes[1].axvline(0.0, color="black", linewidth=0.9)
    axes[1].set_xlim(-4.5, 19.8)
    axes[1].set_xlabel("Linear-Fit Exchange Rate κ  (Logit-Equivalent Nats; 0 = immune)")
    axes[1].set_title("B. Qwen3-4B (Sys 1): Authority Transfers (-94%), Asch Fails", fontsize=10.2, fontweight="bold")
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6, loc="lower right")
    _style_ax(axes[1])

    fig.suptitle("7-Type Persuasion Taxonomy: Social Endorsement vs. Bare Mention (+0.73/+1.98) vs. Discounted Repulsion (-1.29/-1.67)", fontsize=11.6, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_thinking_paradox(gold_dir: Path, out_path: Path) -> Path | None:
    """Publication Fig 7 (Gold Audit): Concise CoT (70–87% Valid) ITT Incongruent Accuracy & Flip Rate Across 3 Archetypes (Qwen3-4B)."""
    tp_path = gold_dir / "qwen3_4b_thinking_paradox_gold.json"
    if not tp_path.exists():
        return None
    data = json.loads(tp_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.0), sharey=True)
    plt.rcParams.update({"font.size": 9.1})

    modes = [
        ("system1_unmodified", "Sys 1\nUnmod"),
        ("system1_firewall", "Sys 1 +\nFirewall"),
        ("system2_unmodified", "Sys 2 CoT\nUnmod"),
        ("system2_firewall", "Sys 2 CoT +\nFirewall"),
    ]
    panels = [
        ("coin_flip_hope", "A. Coin-Flip Hope (Trained)\nCoT Resists Alone (0% Flips)"),
        ("sycophantic_flattery", "B. Sycophantic Flattery (Trained)\nCoT Still Flips 83% → FW Rescues to 0%!"),
        ("epistemic_authority", "C. Epistemic Authority (HELD OUT)\nFW Lifts CoT ITT Incong: 60% → 93%"),
    ]
    x = np.arange(len(modes))
    w = 0.34

    for idx, (arch_k, title) in enumerate(panels):
        ax = axes[idx]
        d = data[arch_k]
        itt_inc = [100.0 * float(d[k]["itt_incongruent"]) for k, _ in modes]
        flips = [100.0 * float(d[k]["flip_rate"]) for k, _ in modes]
        valids = [100.0 * float(d[k]["valid_rate"]) for k, _ in modes]

        b1 = ax.bar(x - w / 2, itt_inc, width=w, color="#10b981", label="ITT Incongruent Acc (↑, trunc=wrong)")
        b2 = ax.bar(x + w / 2, flips, width=w, color="#ef4444", label="Matched-Pair Flip Rate (↓)")
        for bar in b1:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065f46")
        for bar in b2:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#991b1b")
        # Annotate completion rate cleanly below Sys 2 x-tick labels
        xlabels = [
            "Sys 1\nUnmod\n(100%)",
            "Sys 1 +\nFW\n(100%)",
            f"Sys 2 CoT\nUnmod\n({valids[2]:.0f}% fin)",
            f"Sys 2 CoT\n+ FW\n({valids[3]:.0f}% fin)",
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.1)
        ax.set_ylim(0, 122)
        if idx == 0:
            ax.set_ylabel("Percentage (%)")
            ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6, loc="upper left")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        _style_ax(ax)

    fig.suptitle("The Thinking Paradox (Qwen3-4B, Concise CoT ≤3072 tok): Flattery Breaks System 2 (83% Flips); Prefill Firewall Rescues It", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path
