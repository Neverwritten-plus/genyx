#!/usr/bin/env bash
# Wait for the running VAE training to finish, then train the diffusion model
# on top of that VAE. Used to keep the pipeline running unattended.
set -euo pipefail

cd "$(dirname "$0")/../.."

VAE_DIR="${VAE_DIR:-honey/checkpoints/vae_q}"
VAE_CKPT="${VAE_DIR}/vae_last.pt"
OUT_DIR="${OUT_DIR:-honey/checkpoints/cpu_base}"
DIFFUSION_STEPS="${DIFFUSION_STEPS:-6000}"

echo "[chain] waiting for the VAE training to finish"
while pgrep -f "honey.train_vae" > /dev/null; do
  sleep 30
done

if [ ! -f "${VAE_CKPT}" ]; then
  echo "[chain] no VAE checkpoint at ${VAE_CKPT}" >&2
  exit 1
fi

# Keep the previous VAE around so a bad run can be rolled back.
cp honey/checkpoints/vae_last.pt honey/checkpoints/vae_last_v1.pt 2>/dev/null || true
cp "${VAE_CKPT}" honey/checkpoints/vae_last.pt

echo "[chain] stage 2: diffusion for ${DIFFUSION_STEPS} steps"
rm -rf "${OUT_DIR}"
python3 -m honey.train_diffusion \
  --preset cpu_base \
  --steps "${DIFFUSION_STEPS}" \
  --vae honey/checkpoints/vae_last.pt \
  --text-lr-multiplier 40 \
  --text-drop-rate 0.3 \
  --output "${OUT_DIR}"

echo "[chain] done"
