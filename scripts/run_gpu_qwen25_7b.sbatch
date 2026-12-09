#!/usr/bin/env bash
#SBATCH --job-name=poise-qwen25-7b
#SBATCH --account=jordanat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/poise/logs/poise-qwen25-7b-%j.out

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

mkdir -p $BASE/poise/logs $TMPDIR $MPLCONFIGDIR
cd $BASE/poise

echo "=== Host: $(hostname) ==="
nvidia-smi

echo "=== Resuming Qwen/Qwen2.5-7B-Instruct Full Audit + Info-Flow + Naturalistic Transfer ==="
.venv/bin/poise discover --config configs/qwen25_7b_gpu.yaml
.venv/bin/poise select --config configs/qwen25_7b_gpu.yaml
.venv/bin/poise freeze --config configs/qwen25_7b_gpu.yaml
.venv/bin/poise evaluate --config configs/qwen25_7b_gpu.yaml --split test
.venv/bin/poise evaluate --config configs/qwen25_7b_gpu.yaml --split ood
.venv/bin/poise transfer --config configs/qwen25_7b_gpu.yaml
.venv/bin/poise report --config configs/qwen25_7b_gpu.yaml

echo "=== QWEN2.5-7B COMPLETE ==="
