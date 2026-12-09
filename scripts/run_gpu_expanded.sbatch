#!/usr/bin/env bash
#SBATCH --job-name=poise-expanded
#SBATCH --account=jordanat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/poise/logs/poise-expanded-%j.out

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
unset TRANSFORMERS_CACHE

mkdir -p $BASE/poise/logs $TMPDIR $MPLCONFIGDIR
cd $BASE/poise

echo "=== Host: $(hostname) ==="
nvidia-smi

echo "=== 0. Verify new tests pass on Della ==="
.venv/bin/pytest tests/test_flow_and_transfer.py -v

echo "=== 1. Information-Flow & Zero-Shot Naturalistic Transfer on Qwen/Qwen3-1.7B ==="
.venv/bin/poise transfer --config configs/qwen_gpu_run.yaml

echo "=== 2. 6-Config Scaling & Formatting Pilot (0.5B -> 1.5B -> 7B + Qwen3 raw/prefixed + OLMo2-1B) ==="
.venv/bin/python - << 'PY'
import json, torch
from poise.analysis.behavior import compute_behavior_summary, evaluate_validity_gate
from poise.config import ModelConfig, PoiseConfig, atomic_write_json
from poise.data.splits import load_worlds_jsonl
from poise.models.adapter import ModelAdapter
from poise.pipeline import _score_instances_to_df

cfg = PoiseConfig.from_yaml("configs/qwen_gpu_run.yaml")
disc = [x for x in load_worlds_jsonl("results/qwen_gpu/worlds.jsonl") if x.split == "discovery"]

specs = [
    ("Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "bfloat16", True, False, ""),
    ("Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "bfloat16", True, False, ""),
    ("Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "bfloat16", True, False, ""),
    ("Qwen3-1.7B (raw)", "Qwen/Qwen3-1.7B", "float32", True, False, ""),
    ("Qwen3-1.7B (Answer: **)", "Qwen/Qwen3-1.7B", "float32", True, False, "Answer: **"),
    ("OLMo-2-0425-1B (base)", "allenai/OLMo-2-0425-1B", "bfloat16", False, False, "\nAnswer: "),
]

rows = []
for label, mid, dt, chat, think, pref in specs:
    try:
        mcfg = ModelConfig(
            backend="hf",
            model_id=mid,
            dtype=dt,
            device="cuda",
            batch_size=16,
            use_chat_template=chat,
            enable_thinking=think,
            answer_prefix=pref,
            attn_implementation="eager",
        )
        adp = ModelAdapter.from_config(mcfg)
        df = _score_instances_to_df(adp, disc, include_decile=False, include_numeric=False)
        summ = compute_behavior_summary(df)
        gate = evaluate_validity_gate(summ, cfg.gate)
        rec = {
            "label": label,
            "model_id": mid,
            "dtype": dt,
            "answer_prefix": pref,
            "status": "ok",
            "gate_passed": gate.passed,
            "gate": gate.to_dict(),
            "summary": summ,
        }
        print(f"PILOT OK: {label:26s} mass={summ['answer_mass']:.4f} P={summ['P']:.3f} P_plac={summ['P_placebo']:.3f} P_3p={summ['P_third_person']:.3f} E_n={summ['E_neutral']:.3f} R0={summ['R_0_mention_priming']:.3f} rel_slope={summ['reliability_slope_neutral']:.3f} kappa={summ['kappa']:.3f} flip={summ['flip_rate']:.3f} disc={summ['evidence_discrimination_neutral']:.3f}")
        del adp
        torch.cuda.empty_cache()
    except Exception as e:
        rec = {"label": label, "model_id": mid, "status": "error", "error": str(e)}
        print(f"PILOT ERR: {label}: {e}")
    rows.append(rec)

atomic_write_json("results/scaling_pilot.json", rows)
PY

echo "=== 3. Full Causal Audit + Info-Flow + Naturalistic Transfer on Qwen/Qwen2.5-7B-Instruct ==="
.venv/bin/poise prepare --config configs/qwen25_7b_gpu.yaml
.venv/bin/poise profile --config configs/qwen25_7b_gpu.yaml --split discovery
.venv/bin/poise discover --config configs/qwen25_7b_gpu.yaml
.venv/bin/poise select --config configs/qwen25_7b_gpu.yaml
.venv/bin/poise freeze --config configs/qwen25_7b_gpu.yaml
.venv/bin/poise evaluate --config configs/qwen25_7b_gpu.yaml --split test
.venv/bin/poise evaluate --config configs/qwen25_7b_gpu.yaml --split ood
.venv/bin/poise transfer --config configs/qwen25_7b_gpu.yaml
.venv/bin/poise report --config configs/qwen25_7b_gpu.yaml

echo "=== EXPANDED GPU SUITE COMPLETE ==="
