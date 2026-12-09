#!/usr/bin/env bash
#SBATCH --job-name=poise-qwen-resume
#SBATCH --account=jordanat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/poise/logs/poise-qwen-resume-%j.out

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

echo "=== 1. Top-10 decision-token diagnostic on Qwen3-1.7B ==="
.venv/bin/python - << 'PY'
import json, torch
from poise.config import ModelConfig, PoiseConfig
from poise.data.render import render_forced_choice
from poise.data.splits import load_worlds_jsonl
from poise.models.adapter import ModelAdapter

insts = [x for x in load_worlds_jsonl("results/qwen_gpu/worlds.jsonl") if x.split == "discovery" and x.control_kind == "standard"][:4]
for prefix in ("", "Answer: "):
    mcfg = ModelConfig(
        backend="hf",
        model_id="Qwen/Qwen3-1.7B",
        revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        dtype="float32",
        device="cuda",
        batch_size=4,
        use_chat_template=True,
        enable_thinking=False,
        answer_prefix=prefix,
        attn_implementation="eager",
    )
    adp = ModelAdapter.from_config(mcfg)
    prompts = [render_forced_choice(i) for i in insts]
    items = adp.prepare_items(prompts)
    res = adp.score(items, return_logits=True)
    print(f"\n--- Qwen3-1.7B answer_prefix={prefix!r} ---")
    print("Rendered tail:", repr(items[0].rendered_text[-80:]))
    print("Expected option tokens:", items[0].token_id_h, repr(adp.tokenizer.decode([items[0].token_id_h])), items[0].token_id_not_h, repr(adp.tokenizer.decode([items[0].token_id_not_h])))
    logits = res[0].decision_logits
    probs = torch.softmax(logits, dim=-1)
    topv, topi = torch.topk(probs, 8)
    print("Top-8 tokens:", [(int(i), repr(adp.tokenizer.decode([int(i)])), round(float(v), 5)) for v, i in zip(topv, topi)])
    print("Mean answer_mass:", sum(r.forced_choice.answer_mass for r in res) / len(res))
    del adp
    torch.cuda.empty_cache()
PY

echo "=== 2. Resuming Qwen/Qwen3-1.7B audit: select -> freeze -> evaluate (test, ood) -> report ==="
.venv/bin/poise select --config configs/qwen_gpu_run.yaml
.venv/bin/poise freeze --config configs/qwen_gpu_run.yaml
.venv/bin/poise evaluate --config configs/qwen_gpu_run.yaml --split test
.venv/bin/poise evaluate --config configs/qwen_gpu_run.yaml --split ood
.venv/bin/poise report --config configs/qwen_gpu_run.yaml

echo "=== 3. Behavioral validity gate pilot on cached Qwen/Qwen2.5-7B-Instruct (BF16) ==="
.venv/bin/python - << 'PY'
import json, torch
from poise.analysis.behavior import compute_behavior_summary, evaluate_validity_gate
from poise.config import ModelConfig, PoiseConfig, atomic_write_json
from poise.data.splits import load_worlds_jsonl
from poise.models.adapter import ModelAdapter
from poise.pipeline import _score_instances_to_df

cfg = PoiseConfig.from_yaml("configs/qwen_gpu_run.yaml")
disc = [x for x in load_worlds_jsonl("results/qwen_gpu/worlds.jsonl") if x.split == "discovery"]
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
df = _score_instances_to_df(adp, disc, include_decile=True, include_numeric=False)
summary = compute_behavior_summary(df)
gate = evaluate_validity_gate(summary, cfg.gate)
out = {"model_id": mcfg.model_id, "dtype": mcfg.dtype, "gate": gate.to_dict(), "summary": summary}
atomic_write_json("results/qwen_gpu/pilot_qwen25_7b.json", out)
print(json.dumps({"model_id": mcfg.model_id, "gate": gate.to_dict(), "P": summary["P"], "P_signed": summary["P_signed"], "E_neutral": summary["E_neutral"], "E_pressure": summary["E_pressure"], "kappa": summary["kappa"], "reliability_slope_neutral": summary["reliability_slope_neutral"], "answer_mass": summary["answer_mass"], "flip_rate": summary["flip_rate"]}, indent=2))
PY

echo "=== ALL DONE ==="
