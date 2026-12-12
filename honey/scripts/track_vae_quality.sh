#!/usr/bin/env bash
# Track VAE reconstruction quality over the course of training so progress is
# measured rather than guessed.
set -uo pipefail

cd "$(dirname "$0")/../.."

CKPT="${CKPT:-honey/checkpoints/vae_q/vae_last.pt}"
LOG="${LOG:-honey/checkpoints/vae_quality.log}"
EVERY="${EVERY:-2400}"
BATCHES="${BATCHES:-3}"

while pgrep -f "honey.train_vae" > /dev/null; do
  if [ -f "${CKPT}" ]; then
    {
      echo "--- $(date -u +%H:%M:%S) ---"
      # A short, low-priority evaluation on purpose: the training run has only
      # two cores and a heavy evaluation steals them from it.
      nice -n 19 python3 -m honey.evaluate_vae --checkpoint "${CKPT}" --batches "${BATCHES}" 2>&1 | grep -E "step|MAE|contrast"
    } >> "${LOG}"
  fi
  sleep "${EVERY}"
done

if [ -f "${CKPT}" ]; then
  {
    echo "--- $(date -u +%H:%M:%S) final ---"
    python3 -m honey.evaluate_vae --checkpoint "${CKPT}" --batches 8 2>&1 | grep -E "step|MAE|contrast"
  } >> "${LOG}"
fi
