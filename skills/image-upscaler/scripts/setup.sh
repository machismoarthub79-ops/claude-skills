#!/usr/bin/env bash
# Install dependencies and download EDSR / FSRCNN models for image-upscaler.
# Usage: bash setup.sh [--realesrgan] [--faces] [MODELS_DIR] [SCALES...]   (defaults: ~/sr_models, scales 2 3 4)
#   --realesrgan  also install PyTorch + spandrel and download the free Real-ESRGAN
#                 weights (adds fine detail like fur/skin). Big: ~4 GB of pip packages.
#   --faces       also install PyTorch + spandrel and download GFPGAN (face restoration,
#                 ~350 MB) and the YuNet face detector (~230 KB).
set -euo pipefail

GAN=0
FACES=0
while [ "${1:-}" = "--realesrgan" ] || [ "${1:-}" = "--faces" ]; do
  [ "$1" = "--realesrgan" ] && GAN=1
  [ "$1" = "--faces" ] && FACES=1
  shift
done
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
if [ "$GAN" = 1 ] || [ "$FACES" = 1 ]; then
  python3 -m pip install -q torch spandrel 2>/dev/null \
    || python3 -m pip install -q --break-system-packages torch spandrel
  python3 -c "import torch, spandrel" || { echo "torch/spandrel import failed" >&2; exit 1; }
fi

if [ "$GAN" = 1 ]; then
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
fi

if [ "$FACES" = 1 ]; then
  # GFPGAN v1.4 (~330 MB). The YuNet detector lives in a Git LFS repo: use media.githubusercontent.com,
  # a plain raw URL only returns a 130-byte pointer file. Its hash is checked below.
  [ -s GFPGANv1.4.pth ] || curl -fsSL -o GFPGANv1.4.pth \
    "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
  [ -s face_detection_yunet_2023mar.onnx ] || curl -fsSL -o face_detection_yunet_2023mar.onnx \
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
  if [ "$(wc -c < GFPGANv1.4.pth)" -lt 100000000 ]; then
    echo "Broken download: $MODELS_DIR/GFPGANv1.4.pth (blocked?). Delete it and retry." >&2
    exit 1
  fi
  SUM="$(sha256sum face_detection_yunet_2023mar.onnx | cut -d' ' -f1)"
  if [ "$SUM" != "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4" ]; then
    echo "Bad face detector file (hash mismatch). Delete $MODELS_DIR/face_detection_yunet_2023mar.onnx and retry." >&2
    exit 1
  fi
fi
ls -la "$MODELS_DIR"
echo "Ready."
