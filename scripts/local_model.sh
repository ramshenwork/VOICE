#!/usr/bin/env bash
# Run Riya on an open model on this Mac, and fine-tune it on your own conversations.
#
# Uses Apple's MLX (fast on M-series chips) in its own virtualenv, .venv-mlx, so
# it can't disturb Riya's main environment.
#
#   scripts/local_model.sh setup            install mlx-lm into .venv-mlx
#   scripts/local_model.sh serve            serve the base model (OpenAI-compatible API)
#   scripts/local_model.sh serve tuned      serve it with your fine-tuned adapter
#   scripts/local_model.sh train            fine-tune (LoRA) on data/training/
#
# MODEL defaults to Qwen3 8B, 4-bit (~4.6 GB download, ~6 GB RAM to run).
# On a 16 GB Mac, MODEL=mlx-community/Qwen3-4B-4bit is lighter and faster.
# Then point Riya at it in .env (see training/README.md).
set -euo pipefail

cd "$(dirname "$0")/.."
VENV=.venv-mlx
MODEL="${MODEL:-mlx-community/Qwen3-8B-4bit}"
PORT="${PORT:-8080}"
ADAPTER="${ADAPTER:-adapters/riya}"
DATA="${DATA:-data/training}"
ITERS="${ITERS:-600}"

case "${1:-}" in
  setup)
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install --upgrade pip
    "$VENV/bin/pip" install "mlx-lm>=0.26"
    echo "Ready. Next: scripts/local_model.sh serve"
    ;;
  serve)
    args=(--model "$MODEL" --host 127.0.0.1 --port "$PORT")
    if [[ "${2:-}" == "tuned" ]]; then
      [[ -d "$ADAPTER" ]] || { echo "No adapter at $ADAPTER. Run train first."; exit 1; }
      args+=(--adapter-path "$ADAPTER")
    fi
    exec "$VENV/bin/mlx_lm.server" "${args[@]}"
    ;;
  train)
    [[ -s "$DATA/train.jsonl" && -s "$DATA/valid.jsonl" ]] || {
      echo "No training data. Run: .venv/bin/python -m training export"; exit 1; }
    mkdir -p "$ADAPTER"
    exec "$VENV/bin/mlx_lm.lora" --model "$MODEL" --train --data "$DATA" \
      --adapter-path "$ADAPTER" --iters "$ITERS" --batch-size 1 --num-layers 8 \
      --grad-checkpoint --mask-prompt
    ;;
  *)
    sed -n '2,16p' "$0"
    exit 1
    ;;
esac
