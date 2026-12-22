#!/bin/bash
set -e

source .venv/bin/activate
python3 prepare_dataset.py

echo "==> Running 150-iteration 4-bit QLoRA fine-tuning (memory-safe for 16 GB Macs)..."
caffeinate -i mlx_lm.lora \
  --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
  --train \
  --data ./data \
  --batch-size 1 \
  --grad-accumulation-steps 4 \
  --num-layers 8 \
  --max-seq-length 1024 \
  --grad-checkpoint \
  --learning-rate 1e-5 \
  --iters 150 \
  --steps-per-report 10 \
  --steps-per-eval 25 \
  --val-batches -1 \
  --save-every 50 \
  --adapter-path ./adapters

echo "==> Fusing LoRA adapters into standalone 4-bit model..."
mlx_lm.fuse \
  --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
  --adapter-path ./adapters \
  --save-path ./fused_tutor_4bit

echo "==> Done! Launch your fine-tuned tutor anytime with: source .venv/bin/activate && streamlit run app.py"
