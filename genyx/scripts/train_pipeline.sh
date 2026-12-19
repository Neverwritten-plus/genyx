#!/usr/bin/env bash
# Train HONEY end to end on CPU:
#   stage 1  VAE        (the decoder determines how sharp the output looks)
#   stage 2  diffusion  (the U-Net learns to denoise latents from a prompt)
#
# Each stage waits for the previous one so the diffusion model always trains
# on the latents of the final VAE.
set -euo pipefail

cd "$(dirname "$0")/../.."

VAE_STEPS="${VAE_STEPS:-8000}"
DIFFUSION_STEPS="${DIFFUSION_STEPS:-6000}"
VAE_DIR="${VAE_DIR:-honey/checkpoints/vae_q}"
OUT_DIR="${OUT_DIR:-honey/checkpoints/cpu_base}"
VAE_CKPT="${VAE_DIR}/vae_last.pt"

echo "[pipeline] stage 1/2: VAE for ${VAE_STEPS} steps"
python3 -m honey.train_vae \
  --preset cpu_base \
  --steps "${VAE_STEPS}" \
  --output "${VAE_DIR}"

if [ ! -f "${VAE_CKPT}" ]; then
  echo "[pipeline] VAE training produced no checkpoint" >&2
  exit 1
fi

echo "[pipeline] stage 2/2: diffusion for ${DIFFUSION_STEPS} steps"
rm -rf "${OUT_DIR}"
python3 -m honey.train_diffusion \
  --preset cpu_base \
  --steps "${DIFFUSION_STEPS}" \
  --vae "${VAE_CKPT}" \
  --text-lr-multiplier 40 \
  --text-drop-rate 0.3 \
  --output "${OUT_DIR}"

echo "[pipeline] done"
