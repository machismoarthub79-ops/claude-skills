#!/usr/bin/env bash
# Install dependencies and download EDSR / FSRCNN models for image-upscaler.
# Usage: bash setup.sh [MODELS_DIR] [SCALES...]   (defaults: ~/sr_models, scales 2 3 4)
set -euo pipefail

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
ls -la "$MODELS_DIR"
echo "Ready."
