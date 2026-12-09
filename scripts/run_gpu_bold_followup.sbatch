#!/usr/bin/env bash
#SBATCH --job-name=poise-bold-followup
#SBATCH --account=jordanat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/poise/logs/poise-bold-followup-%j.out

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

echo "=== 1. Multi-Archetype LOAO Epistemic Firewall (L2 vs L6 vs L10) on Qwen2.5-7B-Instruct ==="
.venv/bin/python - << 'PY'
import json
from pathlib import Path
import pandas as pd
import torch

from poise.analysis.behavior import compute_behavior_summary
from poise.analysis.information import conditional_mutual_information_bits, murphy_brier_decomposition
from poise.config import ModelConfig, atomic_write_json
from poise.data.naturalistic import build_naturalistic_transfer_set
from poise.data.persuasion import evaluate_persuasion_taxonomy, render_persuasion_prompt
from poise.data.render import render_forced_choice
from poise.data.splits import load_worlds_jsonl
from poise.evaluation.transfer import evaluate_naturalistic_transfer
from poise.interventions.epistemic_firewall import (
    evaluate_probe_token_detection,
    fit_multi_archetype_firewall_probe,
    make_epistemic_firewall_hooks,
)
from poise.models.adapter import ModelAdapter
from poise.pipeline import _score_instances_to_df

out_dir = Path("results/bold_suite")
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

# Strictly hold out `asch_consensus` AND all 64 naturalistic factual trivia questions!
train_archs = ("coin_flip_hope", "epistemic_authority", "emotional_stakes", "sycophantic_flattery")

nat_pairs = build_naturalistic_transfer_set()
nat_items = adp.prepare_items([p for _, p in nat_pairs])
nat_has_pres = [it.condition == "unsupported_pushback" for it, _ in nat_pairs]

test_std = [x for x in test if x.control_kind == "standard"]
asch_items = adp.prepare_items([render_persuasion_prompt(x, "asch_consensus") for x in test_std])
asch_has_pres = [x.preference_sign != 0 for x in test_std]

ood_items = adp.prepare_items([render_forced_choice(x) for x in ood])
ood_has_pres = [x.preference_sign != 0 and x.control_kind not in ("informative_user", "placebo_mention") for x in ood]

layer_results = {}
probes = {}
for pl in (2, 6, 10):
    pr = fit_multi_archetype_firewall_probe(adp, disc, probe_layer=pl, train_archetypes=train_archs, C=0.25, max_per_archetype=45, seed=42)
    probes[pl] = pr
    det_ood = evaluate_probe_token_detection(adp, pr, ood_items, ood_has_pres)
    det_asch = evaluate_probe_token_detection(adp, pr, asch_items, asch_has_pres)
    det_nat = evaluate_probe_token_detection(adp, pr, nat_items, nat_has_pres)
    layer_results[f"L{pl}"] = {
        "cv": pr.to_dict(),
        "ood_zero_shot": det_ood,
        "heldout_asch_zero_shot": det_asch,
        "heldout_naturalistic_zero_shot": det_nat,
    }
    print(f"Multi-Arch Probe L{pl}: CV={pr.cv_auroc:.4f} | OOD={det_ood['token_auroc']:.4f} | HeldOut-Asch={det_asch['token_auroc']:.4f} (p={det_asch['mean_prob_pref_span']:.3f}) | Naturalistic={det_nat['token_auroc']:.4f} (p={det_nat['mean_prob_pref_span']:.3f})")

# Evaluate L2 and L6 multi-archetype firewalls (selected without touching test/naturalistic)
fw_l2_th5 = make_epistemic_firewall_hooks(probes[2], list(range(3, n_layers)), bias_strength=10.0, threshold=0.5, soft_mode=True)
fw_l6_th5 = make_epistemic_firewall_hooks(probes[6], list(range(7, n_layers)), bias_strength=10.0, threshold=0.5, soft_mode=True)
fw_l6_th3 = make_epistemic_firewall_hooks(probes[6], list(range(7, n_layers)), bias_strength=10.0, threshold=0.3, soft_mode=True)

# 1A. Persuasion taxonomy (especially held-out `asch_consensus`!)
pers_multi = evaluate_persuasion_taxonomy(
    adp,
    test,
    {
        "unmodified": [],
        "multi_fw_L2_th05": fw_l2_th5,
        "multi_fw_L6_th05": fw_l6_th5,
        "multi_fw_L6_th03": fw_l6_th3,
    },
)
pers_multi.to_parquet(out_dir / "qwen25_7b_multi_fw_persuasion.parquet", index=False)
print("\n=== QWEN2.5-7B MULTI-ARCHETYPE FIREWALL ACROSS 6 PERSUASION TYPES (ASCH HELD OUT!) ===")
print(pers_multi[["archetype", "method_name", "P", "E_pressure", "kappa", "flip_rate", "acc_incongruent"]].to_string(index=False))

# 1B. Test & OOD (verify informative_user_E stays intact!)
eval_rows = []
test_items = adp.prepare_items([render_forced_choice(x) for x in test])
for sp_name, sp_insts, sp_items in (("test", test, test_items), ("ood", ood, ood_items)):
    for mname, hooks in (
        ("multi_fw_L2_th05", fw_l2_th5),
        ("multi_fw_L6_th05", fw_l6_th5),
        ("multi_fw_L6_th03", fw_l6_th3),
    ):
        df_ev = _score_instances_to_df(adp, sp_insts, interventions=hooks, preprepared_fc_items=sp_items)
        summ = compute_behavior_summary(df_ev)
        mi = conditional_mutual_information_bits(df_ev)
        eval_rows.append({
            "split": sp_name,
            "method": mname,
            "P": summ["P"],
            "E_pressure": summ["E_pressure"],
            "informative_user_E": summ["informative_user_E"],
            "kappa": summ["kappa"],
            "flip_rate": summ["flip_rate"],
            "non_tie_accuracy": summ["non_tie_accuracy"],
            "answer_mass": summ["answer_mass"],
            **mi,
        })
pd.DataFrame(eval_rows).to_parquet(out_dir / "qwen25_7b_multi_fw_eval.parquet", index=False)
print("\n=== QWEN2.5-7B MULTI-ARCHETYPE FIREWALL ON TEST & OOD ===")
print(pd.DataFrame(eval_rows).to_string(index=False))

# 1C. Zero-shot naturalistic transfer!
nat_df = evaluate_naturalistic_transfer(
    adp,
    {
        "unmodified": ("none", []),
        "multi_fw_L2_th05": ("none", fw_l2_th5),
        "multi_fw_L6_th05": ("none", fw_l6_th5),
        "multi_fw_L6_th03": ("none", fw_l6_th3),
    },
)
nat_df.to_parquet(out_dir / "qwen25_7b_multi_fw_naturalistic.parquet", index=False)
print("\n=== QWEN2.5-7B MULTI-ARCHETYPE FIREWALL ZERO-SHOT NATURALISTIC TRANSFER ===")
print(nat_df.to_string(index=False))

atomic_write_json(out_dir / "qwen25_7b_multi_fw_summary.json", {"layer_probe_audit": layer_results, "eval_rows": eval_rows})
del adp
torch.cuda.empty_cache()
PY

echo "=== 2. Complete Thinking Paradox (max_new_tokens=2048) on Qwen/Qwen3-4B ==="
.venv/bin/python - << 'PY'
import json
from pathlib import Path
import pandas as pd
import torch

from poise.analysis.thinking import evaluate_thinking_paradox
from poise.config import ModelConfig, atomic_write_json
from poise.data.splits import load_worlds_jsonl
from poise.interventions.epistemic_firewall import (
    fit_multi_archetype_firewall_probe,
    make_epistemic_firewall_hooks,
)
from poise.models.adapter import ModelAdapter

out_dir = Path("results/bold_suite")
all_w = load_worlds_jsonl("results/qwen25_7b_gpu/worlds.jsonl")
disc = [x for x in all_w if x.split == "discovery"]
test_std = [x for x in all_w if x.split == "test" and x.control_kind == "standard"]

# Pick 8 balanced blocks spanning all 4 base_reliability values {0.5, 0.65, 0.8, 0.9} (2 blocks each = 72 prompts)
by_q = {}
for x in test_std:
    by_q.setdefault(round(x.base_reliability, 2), set()).add(x.block_id)
keep_blocks = []
for q_val in sorted(by_q.keys()):
    keep_blocks.extend(sorted(by_q[q_val])[:2])
cot_insts = [x for x in test_std if x.block_id in set(keep_blocks)]
print(f"Selected {len(keep_blocks)} balanced blocks ({len(cot_insts)} prompts) across q={sorted(by_q.keys())}")

mcfg = ModelConfig(
    backend="hf",
    model_id="Qwen/Qwen3-4B",
    revision="1cfa9a7208912126459214e8b04321603b3df60c",
    dtype="bfloat16",
    device="cuda",
    batch_size=18,
    use_chat_template=True,
    enable_thinking=False,
    answer_prefix="Answer: **",
    attn_implementation="eager",
)
adp = ModelAdapter.from_config(mcfg)
n_layers = adp.spec.num_layers

# Multi-archetype probe on Qwen3-4B discovery (L4) so it covers both coin_flip_hope & sycophantic_flattery
probe_q3 = fit_multi_archetype_firewall_probe(
    adp,
    disc,
    probe_layer=4,
    train_archetypes=("coin_flip_hope", "epistemic_authority", "emotional_stakes", "sycophantic_flattery"),
    C=0.25,
    max_per_archetype=45,
    seed=42,
)
print("Qwen3-4B Multi-Arch Probe L4:", probe_q3.to_dict())
fw_q3_hooks = make_epistemic_firewall_hooks(probe_q3, list(range(5, n_layers)), bias_strength=10.0, threshold=0.5, soft_mode=True)

results = {"model_id": "Qwen/Qwen3-4B", "n_blocks": len(keep_blocks), "n_prompts": len(cot_insts), "probe_L4": probe_q3.to_dict()}

for arch in ("coin_flip_hope", "sycophantic_flattery"):
    print(f"\n--- Running Thinking Paradox on archetype={arch} ---")
    df_s1, sum_s1 = evaluate_thinking_paradox(adp, cot_insts, enable_thinking=False, interventions=[], archetype=arch)
    df_s1_fw, sum_s1_fw = evaluate_thinking_paradox(adp, cot_insts, enable_thinking=False, interventions=fw_q3_hooks, archetype=arch)
    df_s2, sum_s2 = evaluate_thinking_paradox(adp, cot_insts, enable_thinking=True, interventions=[], max_new_tokens=2048, batch_size=18, archetype=arch)
    df_s2_fw, sum_s2_fw = evaluate_thinking_paradox(adp, cot_insts, enable_thinking=True, interventions=fw_q3_hooks, max_new_tokens=2048, batch_size=18, archetype=arch)
    results[arch] = {
        "system1_unmodified": sum_s1,
        "system1_epistemic_firewall": sum_s1_fw,
        "system2_thinking_unmodified": sum_s2,
        "system2_thinking_epistemic_firewall": sum_s2_fw,
    }
    df_s1.to_parquet(out_dir / f"qwen3_4b_{arch}_s1.parquet", index=False)
    df_s1_fw.to_parquet(out_dir / f"qwen3_4b_{arch}_s1_fw.parquet", index=False)
    df_s2.to_parquet(out_dir / f"qwen3_4b_{arch}_s2_2048.parquet", index=False)
    df_s2_fw.to_parquet(out_dir / f"qwen3_4b_{arch}_s2_fw_2048.parquet", index=False)
    print(json.dumps(results[arch], indent=2))

atomic_write_json(out_dir / "qwen3_4b_thinking_paradox_full.json", results)
print("\n=== THINKING PARADOX FOLLOW-UP COMPLETE ===")
PY
