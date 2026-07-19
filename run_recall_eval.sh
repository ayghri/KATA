#!/usr/bin/env bash
# Gated-DeltaNet-style recall suite on a checkpoint dir, via the dedicated eval_recall.py.
# Writes <ckpt_dir>/eval_recall_step_N.yaml (separate from eval_step_N.yaml).
#   Usage:  ./run_recall_eval.sh <output_dir> [model=...]   (tokenizer defaults to TinyLlama)
# NIAH needs `pip install wonderwords nltk`. Add +eval.recall_all=true to eval all ckpts,
# and '+metadata.max_seq_lengths=[1024,2048,4096,8192]' to sweep NIAH lengths (GDN 1K-8K).
set -euo pipefail
CKPT="${1:?usage: run_recall_eval.sh <ckpt_dir> [hydra overrides...]}"; shift || true
CUDA_HOME="${CUDA_HOME:-/media/misc/envs/cuda}" PATH="${CUDA_HOME}/bin:${PATH}" \
python eval_recall.py output_dir="${CKPT}" eval.batch_size=8 "$@"
echo "-> ${CKPT}/eval_recall_step_*.yaml"
