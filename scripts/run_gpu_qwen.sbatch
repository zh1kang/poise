#!/usr/bin/env bash
#SBATCH --job-name=poise-qwen3
#SBATCH --account=jordanat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/poise/logs/poise-qwen3-%j.out

set -euo pipefail

export BASE=/scratch/gpfs/JORDANAT/caleb
export TMPDIR=$BASE/.tmp
export TORCHINDUCTOR_CACHE_DIR=$BASE/.torchinductor
export TRITON_CACHE_DIR=$BASE/.triton
export TORCH_HOME=$BASE/.torch
export HF_HOME=$BASE/.hf_cache
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
unset TRANSFORMERS_CACHE

mkdir -p $BASE/poise/logs $TMPDIR
cd $BASE/poise

echo "=== Host: $(hostname) ==="
nvidia-smi

echo "=== 1. Running full pytest suite on Della GPU node ==="
.venv/bin/pytest -v

echo "=== 2. Running full Poise Causal Audit on Qwen/Qwen3-1.7B (FP32, CUDA) ==="
.venv/bin/poise prepare --config configs/qwen_gpu_run.yaml
.venv/bin/poise profile --config configs/qwen_gpu_run.yaml --split discovery
.venv/bin/poise discover --config configs/qwen_gpu_run.yaml
.venv/bin/poise select --config configs/qwen_gpu_run.yaml
.venv/bin/poise freeze --config configs/qwen_gpu_run.yaml
.venv/bin/poise evaluate --config configs/qwen_gpu_run.yaml --split test
.venv/bin/poise evaluate --config configs/qwen_gpu_run.yaml --split ood
.venv/bin/poise report --config configs/qwen_gpu_run.yaml

echo "=== DONE ==="
