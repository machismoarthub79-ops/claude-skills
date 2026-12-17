#!/usr/bin/env python3
"""Upscale images 2x/3x/4x, then sharpen.

Models: EDSR / FSRCNN (OpenCV dnn_superres, restore only) and Real-ESRGAN
(PyTorch, also paints in believable fine detail such as fur, skin, fabric).

Usage:
    python3 upscale.py IMG [IMG ...] [--scale 2|3|4]
                       [--model auto|edsr|fsrcnn|realesrgan|realesrgan-fast]
                       [--sharpen auto|none|light|medium|strong]
                       [--out DIR] [--width PX] [--height PX] [--models DIR]
"""
import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageFilter

EDSR_MAX_MP = 0.5  # auto mode: best model up to this many megapixels, fast model above

# Real-ESRGAN weights (free, from GitHub releases). Both are native 4x.
GAN_MODELS = {
    "realesrgan": "RealESRGAN_x4plus.pth",       # best detail, ~70 s per 0.5 MP on CPU
    "realesrgan-fast": "realesr-general-x4v3.pth",  # ~5 s per 0.5 MP on CPU, slightly less smooth
}
GAN_TILE, GAN_PAD = 384, 16  # tiled inference keeps RAM flat on big images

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


def gan_ready(models_dir, name):
    """True if torch + spandrel import and the weights file exists."""
    try:
        import spandrel  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return os.path.isfile(os.path.join(models_dir, GAN_MODELS[name]))


def gan_upsample(model, rgb):
    """Real-ESRGAN 4x on an RGB uint8 array (H,W,3), processed in overlapping tiles."""
    import torch

    h, w = rgb.shape[:2]
    x = torch.from_numpy(rgb).float().div(255).permute(2, 0, 1)[None]
    sc = model.scale
    out = torch.zeros(1, 3, h * sc, w * sc)
    with torch.inference_mode():
        for y0 in range(0, h, GAN_TILE):
            for x0 in range(0, w, GAN_TILE):
                y1, x1 = min(y0 + GAN_TILE, h), min(x0 + GAN_TILE, w)
                py0, px0 = max(y0 - GAN_PAD, 0), max(x0 - GAN_PAD, 0)
                py1, px1 = min(y1 + GAN_PAD, h), min(x1 + GAN_PAD, w)
                t = model(x[:, :, py0:py1, px0:px1]).clamp(0, 1)
                oy, ox = (y0 - py0) * sc, (x0 - px0) * sc
                out[:, :, y0 * sc:y1 * sc, x0 * sc:x1 * sc] = t[:, :, oy:oy + (y1 - y0) * sc, ox:ox + (x1 - x0) * sc]
    return (out[0].permute(1, 2, 0).numpy() * 255).round().astype("uint8")


def main():
    p = argparse.ArgumentParser(description="AI image upscaler (EDSR / FSRCNN / Real-ESRGAN)")
    p.add_argument("inputs", nargs="+", help="image files")
    p.add_argument("--scale", type=int, default=4, choices=[2, 3, 4])
    p.add_argument("--model", default="auto",
                   choices=["auto", "edsr", "fsrcnn", "realesrgan", "realesrgan-fast"])
    p.add_argument("--sharpen", default="auto", choices=["auto"] + list(SHARPEN),
                   help="unsharp mask after upscaling (auto: medium for EDSR/FSRCNN, light for Real-ESRGAN)")
    p.add_argument("--out", default="out", help="output folder")
    p.add_argument("--width", type=int, help="exact output width (keeps ratio if height not set)")
    p.add_argument("--height", type=int, help="exact output height (keeps ratio if width not set)")
    p.add_argument("--models", default=os.path.expanduser("~/sr_models"), help="folder with .pb models")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cache = {}

    def gan(name):
        if name not in cache:
            from spandrel import ModelLoader
            m = ModelLoader().load_from_file(os.path.join(a.models, GAN_MODELS[name]))
            m.eval()
            cache[name] = m
        return cache[name]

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
        if a.model == "auto":
            # Prefer Real-ESRGAN when installed (adds fine detail), else classic EDSR / FSRCNN.
            best, fast = ("realesrgan", "realesrgan-fast")
            if gan_ready(a.models, best) and gan_ready(a.models, fast):
                name = best if mp <= EDSR_MAX_MP else fast
            else:
                name = "edsr" if mp <= EDSR_MAX_MP else "fsrcnn"
        else:
            name = a.model

        if name in GAN_MODELS:
            if not gan_ready(a.models, name):
                sys.exit(f"Real-ESRGAN not ready ({name}). Run: bash scripts/setup.sh --realesrgan")
            up = gan_upsample(gan(name), np.ascontiguousarray(rgb[:, :, ::-1]))
            out = Image.fromarray(up)
            if a.scale != 4:  # GAN models are native 4x: resize down to the scale asked for
                out = out.resize((im.width * a.scale, im.height * a.scale), Image.LANCZOS)
        else:
            up = net(name, a.scale).upsample(rgb)
            out = Image.fromarray(up[:, :, ::-1])
        if alpha is not None:
            out.putalpha(alpha.resize(out.size, Image.LANCZOS))

        if a.width or a.height:
            w = a.width or round(out.width * a.height / out.height)
            h = a.height or round(out.height * a.width / out.width)
            out = out.resize((w, h), Image.LANCZOS)

        level = a.sharpen if a.sharpen != "auto" else ("light" if name in GAN_MODELS else "medium")
        out = sharpen(out, level)

        base, ext = os.path.splitext(os.path.basename(f))
        if ext.lower() in (".jpg", ".jpeg") and out.mode == "RGBA":
            out = out.convert("RGB")
        dst = os.path.join(a.out, f"{base}_x{a.scale}{ext}")
        kw = {"quality": 95} if ext.lower() in (".jpg", ".jpeg", ".webp") else {}
        out.save(dst, **kw)
        print(f"{f}: {im.size} -> {out.size} [{name}, sharpen={level}] -> {dst}")


if __name__ == "__main__":
    main()
