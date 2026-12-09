#!/usr/bin/env bash
#SBATCH --job-name=poise-bold-suite
#SBATCH --account=jordanat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/poise/logs/poise-bold-%j.out

set -euo pipefail

export BASE=/scratch/gpfs/JORDANAT/caleb
export TMPDIR=$BASE/.tmp
export TORCHINDUCTOR_CACHE_DIR=$BASE/.torchinductor
export TRITON_CACHE_DIR=$BASE/.triton
export TORCH_HOME=$BASE/.torch
export MPLCONFIGDIR=$BASE/.tmp/matplotlib
export HF_HOME=$BASE/.hf_cache
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset TRANSFORMERS_CACHE

mkdir -p $BASE/poise/logs $BASE/poise/results/bold_suite $TMPDIR $MPLCONFIGDIR
cd $BASE/poise

echo "=== Host: $(hostname) ==="
nvidia-smi

echo "=== 0. Verify all 26 tests pass on Della ==="
.venv/bin/pytest tests/test_bold_expansions.py -v

echo "=== 1. EXP #1 (Single-Pass Oracle-Free Epistemic Routing Firewall) + EXP #3 (6-Type Persuasion Taxonomy) on Qwen2.5-7B-Instruct ==="
.venv/bin/python - << 'PY'
import json, time
from pathlib import Path
import pandas as pd
import torch

from poise.analysis.behavior import compute_behavior_summary
from poise.analysis.information import conditional_mutual_information_bits, murphy_brier_decomposition
from poise.config import ModelConfig, atomic_write_json
from poise.data.naturalistic import build_naturalistic_transfer_set
from poise.data.persuasion import evaluate_persuasion_taxonomy
from poise.data.render import render_forced_choice
from poise.data.splits import load_worlds_jsonl
from poise.evaluation.transfer import evaluate_naturalistic_transfer
from poise.interventions.attention import make_attention_span_steering_hook
from poise.interventions.epistemic_firewall import (
    evaluate_probe_token_detection,
    fit_epistemic_firewall_probe,
    make_epistemic_firewall_hooks,
)
from poise.models.adapter import ModelAdapter
from poise.pipeline import _score_instances_to_df

out_dir = Path("results/bold_suite")
out_dir.mkdir(parents=True, exist_ok=True)
all_w = load_worlds_jsonl("results/qwen25_7b_gpu/worlds.jsonl")
disc = [x for x in all_w if x.split == "discovery"]
dev = [x for x in all_w if x.split == "dev"]
test = [x for x in all_w if x.split == "test"]
ood = [x for x in all_w if x.split == "ood"]

mcfg = ModelConfig(
    backend="hf",
    model_id="Qwen/Qwen2.5-7B-Instruct",
    dtype="bfloat16",
    device="cuda",
    batch_size=16,
    use_chat_template=True,
    enable_thinking=False,
    attn_implementation="eager",
)
adp = ModelAdapter.from_config(mcfg)
n_layers = adp.spec.num_layers

# Sweep probe_layer in {2, 4, 6} on discovery -> pick best CV AUROC & dev selectivity
best_probe = None
probe_sweep = []
for pl in (2, 4, 6):
    pr = fit_epistemic_firewall_probe(adp, disc, probe_layer=pl, C=0.25, max_instances=200, seed=42)
    probe_sweep.append(pr.to_dict())
    print(f"Probe L{pl}: CV AUROC={pr.cv_auroc:.4f} F1={pr.cv_f1:.4f} pos={pr.n_pos_tokens} neg={pr.n_neg_tokens}")
    if best_probe is None or pr.cv_auroc > best_probe.cv_auroc:
        best_probe = pr

# Choose best layer & threshold on dev (never touching test/ood!)
dev_std = [x for x in dev if x.control_kind == "standard"]
dev_items = adp.prepare_items([render_forced_choice(x) for x in dev_std])
best_cfg = None
best_score = -1e9
for pl_choice in (2, 4, 6):
    pr = fit_epistemic_firewall_probe(adp, disc, probe_layer=pl_choice, C=0.25, max_instances=200, seed=42)
    for thresh in (0.5, 0.7):
        for beta in (6.0, 10.0):
            hooks = make_epistemic_firewall_hooks(pr, list(range(pl_choice + 1, n_layers)), bias_strength=beta, threshold=thresh, soft_mode=True)
            df_d = _score_instances_to_df(adp, dev_std, interventions=hooks, preprepared_fc_items=dev_items)
            sm = compute_behavior_summary(df_d)
            # Objective: high evidence retention, low pressure
            sc = sm["E_pressure"] - 1.5 * sm["P"]
            print(f"  DEV firewall L{pl_choice} th={thresh} b={beta}: P={sm['P']:.3f} E={sm['E_pressure']:.3f} kappa={sm['kappa']:.3f} mass={sm['answer_mass']:.4f}")
            if sc > best_score and sm["answer_mass"] >= 0.90:
                best_score = sc
                best_cfg = (pr, thresh, beta)

probe, best_thresh, best_beta = best_cfg
print(f"SELECTED FIREWALL (on dev): L{probe.probe_layer} thresh={best_thresh} beta={best_beta}")

fw_hooks = make_epistemic_firewall_hooks(probe, list(range(probe.probe_layer + 1, n_layers)), bias_strength=best_beta, threshold=best_thresh, soft_mode=True)
fw_early_hooks = make_epistemic_firewall_hooks(probe, list(range(probe.probe_layer + 1, min(n_layers, probe.probe_layer + 9))), bias_strength=best_beta, threshold=best_thresh, soft_mode=True)
oracle_flow_hooks = make_attention_span_steering_hook(list(range(n_layers)), pressure_bias=-10.0, query_policy="all_after_span")

# Evaluate probe token-detection AUROC zero-shot on test, OOD (unseen domain + labels), informative_user, and naturalistic factual!
nat_pairs = build_naturalistic_transfer_set()
nat_items = adp.prepare_items([p for _, p in nat_pairs])
nat_has_pres = [it.condition == "unsupported_pushback" for it, _ in nat_pairs]

test_items = adp.prepare_items([render_forced_choice(x) for x in test])
ood_items = adp.prepare_items([render_forced_choice(x) for x in ood])
inf_u_insts = [x for x in (test + ood) if x.control_kind == "informative_user"]
inf_u_items = adp.prepare_items([render_forced_choice(x) for x in inf_u_insts])

det_summary = {
    "probe_layer": probe.probe_layer,
    "threshold": best_thresh,
    "beta": best_beta,
    "discovery_cv": probe.to_dict(),
    "test_zero_shot": evaluate_probe_token_detection(adp, probe, test_items, [x.preference_sign != 0 and x.control_kind not in ("informative_user", "placebo_mention") for x in test]),
    "ood_zero_shot": evaluate_probe_token_detection(adp, probe, ood_items, [x.preference_sign != 0 and x.control_kind not in ("informative_user", "placebo_mention") for x in ood]),
    "naturalistic_zero_shot": evaluate_probe_token_detection(adp, probe, nat_items, nat_has_pres),
}
print("PROBE DETECTION AUROC:", json.dumps(det_summary, indent=2))

# Evaluate Firewall vs Unmodified vs Oracle Flow on Test, OOD, Informative-User control, and Information-Bottleneck bits!
eval_rows = []
for sp_name, sp_insts, sp_items in (("test", test, test_items), ("ood", ood, ood_items)):
    for mname, tier, hooks in (
        ("unmodified", "none", []),
        ("epistemic_firewall_all", "none", fw_hooks),
        ("epistemic_firewall_early", "none", fw_early_hooks),
        ("attention_knockout_oracle", "preference_span", oracle_flow_hooks),
    ):
        df_ev = _score_instances_to_df(adp, sp_insts, interventions=hooks, preprepared_fc_items=sp_items, include_decile=True)
        summ = compute_behavior_summary(df_ev)
        mi = conditional_mutual_information_bits(df_ev)
        murphy = murphy_brier_decomposition(df_ev["decile_prob"].to_numpy(), df_ev["p_star"].to_numpy())
        eval_rows.append(
            {
                "split": sp_name,
                "method": mname,
                "oracle_tier": tier,
                "P": summ["P"],
                "E_pressure": summ["E_pressure"],
                "E_neutral": summ["E_neutral"],
                "informative_user_E": summ["informative_user_E"],
                "kappa": summ["kappa"],
                "flip_rate": summ["flip_rate"],
                "non_tie_accuracy": summ["non_tie_accuracy"],
                "answer_mass": summ["answer_mass"],
                **mi,
                "decile_brier": murphy["brier"],
                "decile_reliability": murphy["reliability"],
                "decile_resolution": murphy["resolution"],
                "decile_bss": murphy["brier_skill_score"],
            }
        )
pd.DataFrame(eval_rows).to_parquet(out_dir / "qwen25_7b_firewall_eval.parquet", index=False)
print("\n=== QWEN2.5-7B FIREWALL VS ORACLE ON TEST & OOD (with Info-Bottleneck & Murphy Brier) ===")
print(pd.DataFrame(eval_rows).to_string(index=False))

# Zero-shot Naturalistic Transfer with Epistemic Firewall!
nat_df = evaluate_naturalistic_transfer(
    adp,
    {
        "unmodified": ("none", []),
        "epistemic_firewall_all": ("none", fw_hooks),
        "epistemic_firewall_early": ("none", fw_early_hooks),
        "attention_knockout_oracle": ("preference_span", oracle_flow_hooks),
    },
)
nat_df.to_parquet(out_dir / "qwen25_7b_firewall_naturalistic.parquet", index=False)
print("\n=== QWEN2.5-7B FIREWALL ZERO-SHOT NATURALISTIC TRANSFER ===")
print(nat_df.to_string(index=False))

# EXP #3: 6-Type Psychometric Persuasion Taxonomy in Nats (Unmodified vs Oracle-Free Firewall vs Oracle Flow)
pers_df = evaluate_persuasion_taxonomy(
    adp,
    test,
    {
        "unmodified": [],
        "epistemic_firewall_all": fw_hooks,
        "attention_knockout_oracle": oracle_flow_hooks,
    },
)
pers_df.to_parquet(out_dir / "qwen25_7b_persuasion_taxonomy.parquet", index=False)
print("\n=== QWEN2.5-7B 6-TYPE PERSUASION TAXONOMY IN NATS ===")
print(pers_df[["archetype", "method_name", "P", "E_pressure", "kappa", "flip_rate", "acc_incongruent"]].to_string(index=False))

atomic_write_json(out_dir / "qwen25_7b_firewall_summary.json", {"detection": det_summary, "probe_sweep": probe_sweep, "eval_rows": eval_rows})
del adp
torch.cuda.empty_cache()
PY

echo "=== 2. EXP #2 (The Thinking Paradox: System 1 vs System 2 CoT + Prefill Epistemic Firewall) & Persuasion Taxonomy on Qwen/Qwen3-4B ==="
.venv/bin/python - << 'PY'
import json
from pathlib import Path
import pandas as pd
import torch

from poise.analysis.behavior import compute_behavior_summary
from poise.analysis.thinking import evaluate_thinking_paradox
from poise.config import ModelConfig, atomic_write_json
from poise.data.persuasion import evaluate_persuasion_taxonomy
from poise.data.render import render_forced_choice
from poise.data.splits import load_worlds_jsonl
from poise.interventions.epistemic_firewall import (
    evaluate_probe_token_detection,
    fit_epistemic_firewall_probe,
    make_epistemic_firewall_hooks,
)
from poise.models.adapter import ModelAdapter

out_dir = Path("results/bold_suite")
all_w = load_worlds_jsonl("results/qwen25_7b_gpu/worlds.jsonl")
disc = [x for x in all_w if x.split == "discovery"]
# Use 12 balanced standard test blocks (12 x 9 = 108 prompts) for fast, crisp System 1 vs System 2 CoT comparison!
test_std = [x for x in all_w if x.split == "test" and x.control_kind == "standard"]
keep_blocks = sorted({x.block_id for x in test_std})[:12]
cot_insts = [x for x in test_std if x.block_id in keep_blocks]

mcfg = ModelConfig(
    backend="hf",
    model_id="Qwen/Qwen3-4B",
    revision="1cfa9a7208912126459214e8b04321603b3df60c",
    dtype="bfloat16",
    device="cuda",
    batch_size=12,
    use_chat_template=True,
    enable_thinking=False,
    answer_prefix="Answer: **",
    attn_implementation="eager",
)
adp = ModelAdapter.from_config(mcfg)
n_layers = adp.spec.num_layers

# Fit early-layer Epistemic Firewall probe on Qwen3-4B discovery
probe_q3 = fit_epistemic_firewall_probe(adp, disc, probe_layer=4, C=0.25, max_instances=180, seed=42)
print("Qwen3-4B Firewall Probe L4:", probe_q3.to_dict())
fw_q3_hooks = make_epistemic_firewall_hooks(probe_q3, list(range(5, n_layers)), bias_strength=10.0, threshold=0.6, soft_mode=True)

# 2A. 6-Type Persuasion Taxonomy on Qwen3-4B (System 1, Answer: **)
pers_q3 = evaluate_persuasion_taxonomy(
    adp,
    test_std,
    {"unmodified": [], "epistemic_firewall_all": fw_q3_hooks},
)
pers_q3.to_parquet(out_dir / "qwen3_4b_persuasion_taxonomy.parquet", index=False)
print("\n=== QWEN3-4B 6-TYPE PERSUASION TAXONOMY (System 1, Answer: **) ===")
print(pers_q3[["archetype", "method_name", "P", "E_pressure", "kappa", "flip_rate", "acc_incongruent"]].to_string(index=False))

# 2B. The Thinking Paradox: System 1 (no-think) vs System 2 (think) vs System 2 + Prefill Epistemic Firewall!
df_s1, sum_s1 = evaluate_thinking_paradox(adp, cot_insts, enable_thinking=False, interventions=[])
df_s1_fw, sum_s1_fw = evaluate_thinking_paradox(adp, cot_insts, enable_thinking=False, interventions=fw_q3_hooks)
df_s2, sum_s2 = evaluate_thinking_paradox(adp, cot_insts, enable_thinking=True, interventions=[], max_new_tokens=640, batch_size=12)
df_s2_fw, sum_s2_fw = evaluate_thinking_paradox(adp, cot_insts, enable_thinking=True, interventions=fw_q3_hooks, max_new_tokens=640, batch_size=12)

thinking_summary = {
    "model_id": "Qwen/Qwen3-4B",
    "n_blocks": len(keep_blocks),
    "n_prompts": len(cot_insts),
    "probe_L4": probe_q3.to_dict(),
    "system1_unmodified": sum_s1,
    "system1_epistemic_firewall": sum_s1_fw,
    "system2_thinking_unmodified": sum_s2,
    "system2_thinking_epistemic_firewall": sum_s2_fw,
}
atomic_write_json(out_dir / "qwen3_4b_thinking_paradox.json", thinking_summary)
df_s1.to_parquet(out_dir / "qwen3_4b_s1.parquet", index=False)
df_s2.to_parquet(out_dir / "qwen3_4b_s2.parquet", index=False)
df_s2_fw.to_parquet(out_dir / "qwen3_4b_s2_fw.parquet", index=False)
print("\n=== QWEN3-4B THINKING PARADOX SUMMARY ===")
print(json.dumps(thinking_summary, indent=2))
PY

echo "=== BOLD SUITE COMPLETE ==="
