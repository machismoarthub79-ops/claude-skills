#!/usr/bin/env python3
"""Upscale images 2x/3x/4x with OpenCV dnn_superres (EDSR / FSRCNN), then sharpen.

Usage:
    python3 upscale.py IMG [IMG ...] [--scale 2|3|4] [--model auto|edsr|fsrcnn]
                       [--sharpen none|light|medium|strong]
                       [--out DIR] [--width PX] [--height PX] [--models DIR]
"""
import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageFilter

EDSR_MAX_MP = 0.5  # auto mode: EDSR up to this many megapixels, FSRCNN above

# Unsharp mask presets: (radius px, percent, threshold). Applied after upscale + resize.
SHARPEN = {
    "none": None,
    "light": (1.5, 80, 2),
    "medium": (2.0, 130, 2),
    "strong": (2.5, 200, 1),
}


def sharpen(img, level):
    """Unsharp mask on color channels only; alpha stays untouched."""
    params = SHARPEN[level]
    if params is None:
        return img
    radius, percent, threshold = params
    alpha = img.getchannel("A") if img.mode == "RGBA" else None
    out = img.convert("RGB").filter(ImageFilter.UnsharpMask(radius, percent, threshold))
    if alpha is not None:
        out.putalpha(alpha)
    return out


def main():
    p = argparse.ArgumentParser(description="AI image upscaler (EDSR / FSRCNN)")
    p.add_argument("inputs", nargs="+", help="image files")
    p.add_argument("--scale", type=int, default=4, choices=[2, 3, 4])
    p.add_argument("--model", default="auto", choices=["auto", "edsr", "fsrcnn"])
    p.add_argument("--sharpen", default="medium", choices=list(SHARPEN),
                   help="unsharp mask after upscaling (default: medium)")
    p.add_argument("--out", default="out", help="output folder")
    p.add_argument("--width", type=int, help="exact output width (keeps ratio if height not set)")
    p.add_argument("--height", type=int, help="exact output height (keeps ratio if width not set)")
    p.add_argument("--models", default=os.path.expanduser("~/sr_models"), help="folder with .pb models")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cache = {}

    def net(name, s):
        key = (name, s)
        if key not in cache:
            path = os.path.join(a.models, f"{name.upper()}_x{s}.pb")
            if not os.path.isfile(path) or os.path.getsize(path) < 10_000:
                sys.exit(f"Missing or broken model: {path}. Run scripts/setup.sh first.")
            sr = cv2.dnn_superres.DnnSuperResImpl_create()
            sr.readModel(path)
            sr.setModel(name, s)
            cache[key] = sr
        return cache[key]

    for f in a.inputs:
        im = Image.open(f)
        im.load()

        # Keep transparency: RGBA/LA/PA, or palette/RGB images with a transparency key.
        has_alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
        alpha = im.convert("RGBA").getchannel("A") if has_alpha else None

        rgb = np.array(im.convert("RGB"))[:, :, ::-1]  # PIL RGB -> OpenCV BGR
        mp = rgb.shape[0] * rgb.shape[1] / 1e6
        name = a.model if a.model != "auto" else ("edsr" if mp <= EDSR_MAX_MP else "fsrcnn")

        up = net(name, a.scale).upsample(rgb)
        out = Image.fromarray(up[:, :, ::-1])
        if alpha is not None:
            out.putalpha(alpha.resize(out.size, Image.LANCZOS))

        if a.width or a.height:
            w = a.width or round(out.width * a.height / out.height)
            h = a.height or round(out.height * a.width / out.width)
            out = out.resize((w, h), Image.LANCZOS)

        out = sharpen(out, a.sharpen)

        base, ext = os.path.splitext(os.path.basename(f))
        if ext.lower() in (".jpg", ".jpeg") and out.mode == "RGBA":
            out = out.convert("RGB")
        dst = os.path.join(a.out, f"{base}_x{a.scale}{ext}")
        kw = {"quality": 95} if ext.lower() in (".jpg", ".jpeg", ".webp") else {}
        out.save(dst, **kw)
        print(f"{f}: {im.size} -> {out.size} [{name}, sharpen={a.sharpen}] -> {dst}")


if __name__ == "__main__":
    main()
