#!/usr/bin/env bash
# Install dependencies and download EDSR / FSRCNN models for image-upscaler.
# Usage: bash setup.sh [--realesrgan] [MODELS_DIR] [SCALES...]   (defaults: ~/sr_models, scales 2 3 4)
#   --realesrgan  also install PyTorch + spandrel and download the free Real-ESRGAN
#                 weights (adds fine detail like fur/skin). Big: ~4 GB of pip packages.
set -euo pipefail

GAN=0
if [ "${1:-}" = "--realesrgan" ]; then GAN=1; shift; fi
MODELS_DIR="${1:-$HOME/sr_models}"
shift || true
SCALES="${*:-2 3 4}"

# OpenCV 5.x breaks readModel() for these TensorFlow .pb files, so stay on 4.x.
python3 -m pip install -q "opencv-contrib-python-headless<5" pillow 2>/dev/null \
  || python3 -m pip install -q --break-system-packages "opencv-contrib-python-headless<5" pillow

mkdir -p "$MODELS_DIR"
cd "$MODELS_DIR"

RAW=https://raw.githubusercontent.com/Saafke
for s in $SCALES; do
  [ -s "EDSR_x$s.pb" ]   || curl -fsSL -o "EDSR_x$s.pb"   "$RAW/EDSR_Tensorflow/master/models/EDSR_x$s.pb"
  [ -s "FSRCNN_x$s.pb" ] || curl -fsSL -o "FSRCNN_x$s.pb" "$RAW/FSRCNN_Tensorflow/master/models/FSRCNN_x$s.pb"
done

# A real EDSR model is ~38 MB, FSRCNN ~40 KB. A tiny file means the download was blocked.
for f in *.pb; do
  if [ "$(wc -c < "$f")" -lt 10000 ]; then
    echo "Broken download: $MODELS_DIR/$f (blocked?). Delete it and retry." >&2
    exit 1
  fi
done
if [ "$GAN" = 1 ]; then
  python3 -m pip install -q torch spandrel 2>/dev/null \
    || python3 -m pip install -q --break-system-packages torch spandrel
  GH=https://github.com/xinntao/Real-ESRGAN/releases/download
  [ -s RealESRGAN_x4plus.pth ]      || curl -fsSL -o RealESRGAN_x4plus.pth      "$GH/v0.1.0/RealESRGAN_x4plus.pth"
  [ -s realesr-general-x4v3.pth ]   || curl -fsSL -o realesr-general-x4v3.pth   "$GH/v0.2.5.0/realesr-general-x4v3.pth"
  # x4plus ~64 MB, general-x4v3 ~5 MB. Anything tiny means a blocked download.
  for f in RealESRGAN_x4plus.pth realesr-general-x4v3.pth; do
    if [ "$(wc -c < "$f")" -lt 1000000 ]; then
      echo "Broken download: $MODELS_DIR/$f (blocked?). Delete it and retry." >&2
      exit 1
    fi
  done
  python3 -c "import torch, spandrel" || { echo "torch/spandrel import failed" >&2; exit 1; }
fi
ls -la "$MODELS_DIR"
echo "Ready."
