#!/usr/bin/env python3
"""Upscale images 2x/3x/4x, then sharpen.

Models: EDSR / FSRCNN (OpenCV dnn_superres, restore only) and Real-ESRGAN
(PyTorch, also paints in believable fine detail such as fur, skin, fabric).

Optional --faces: finds human faces (OpenCV YuNet) and rebuilds them with GFPGAN
(eyes, teeth, skin), blended back into the upscaled image.

Usage:
    python3 upscale.py IMG [IMG ...] [--scale 2|3|4]
                       [--model auto|edsr|fsrcnn|realesrgan|realesrgan-fast]
                       [--sharpen auto|none|light|medium|strong] [--faces]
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

# Face restoration: GFPGAN v1.4 weights + OpenCV YuNet face detector.
FACE_NET = "GFPGANv1.4.pth"
FACE_DET = "face_detection_yunet_2023mar.onnx"
# FFHQ 512x512 template for the 5 landmarks (eye, eye, nose, mouth corner, mouth corner).
FACE_TEMPLATE = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                          [201.26117, 371.41043], [313.08905, 371.15118]], np.float32)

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


def faces_ready(models_dir):
    try:
        import spandrel  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return all(os.path.isfile(os.path.join(models_dir, f)) for f in (FACE_NET, FACE_DET))


def _srgb_to_lin(x):
    x = x / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(l):
    l = np.clip(l, 0, 1)
    return 255 * np.where(l <= 0.0031308, 12.92 * l, 1.055 * l ** (1 / 2.4) - 0.055)


def match_tone(restored, original, region, exposure=0.0):
    """Keep GFPGAN's own light and shade (contrast), but match the original's average
    brightness and its colour. Copying the original's low-frequency tones instead flattens
    the face and reads as washed out.

    exposure (stops, negative = darker): GFPGAN never darkens an already bright face, so bright
    flash portraits stay overexposed. A real exposure drop in linear light fixes the brightness
    but also lowers contrast and colour (skin turns ashy), so contrast and colour are restored
    in proportion to how much was removed."""
    r = cv2.cvtColor(restored.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    o = cv2.cvtColor(original.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    r[:, :, 0] += o[:, :, 0][region].mean() - r[:, :, 0][region].mean()  # same average brightness
    for c in (1, 2):  # colour: original's low-frequency chroma + GFPGAN's fine chroma detail
        r[:, :, c] = r[:, :, c] - cv2.GaussianBlur(r[:, :, c], (0, 0), 16) + cv2.GaussianBlur(o[:, :, c], (0, 0), 16)
    out = cv2.cvtColor(r.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    if exposure == 0.0:
        return out
    out = _lin_to_srgb(_srgb_to_lin(out) * 2.0 ** exposure)
    darker = max(-exposure, 0.0)
    if darker > 0:
        lab = cv2.cvtColor(out.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        mean = lab[:, :, 0][region].mean()
        lab[:, :, 0] = mean + (lab[:, :, 0] - mean) * (1 + 0.5 * darker)   # contrast back
        lab[:, :, 1:] = 128 + (lab[:, :, 1:] - 128) * (1 + 0.6 * darker)   # colour back
        out = cv2.cvtColor(lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return out.astype(np.float32)


GFPGAN_MIN_SKIN_L = 185.0  # GFPGAN loses contrast below ~L150 and outputs flat grey below ~L100
GFPGAN_MAX_GAIN = 8.0


def skin_gain(img_bgr, region):
    """Linear-light gain that lifts the skin average to what GFPGAN handles well (1.0 if already bright)."""
    lin = _srgb_to_lin(img_bgr.astype(np.float32))

    def mean_l(g):
        lab = cv2.cvtColor(_lin_to_srgb(lin * g).astype(np.uint8), cv2.COLOR_BGR2LAB)
        return float(lab[:, :, 0][region].mean())

    if mean_l(1.0) >= GFPGAN_MIN_SKIN_L:
        return 1.0
    lo, hi = 1.0, GFPGAN_MAX_GAIN
    for _ in range(14):  # bisection on the gain
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_l(mid) < GFPGAN_MIN_SKIN_L else (lo, mid)
    return (lo + hi) / 2


def restore_faces(net, detector, src_bgr, out_bgr, exposure=-0.5, hair_detail=1.0):
    """Rebuild every face found in src_bgr (small original) inside out_bgr (upscaled).

    Per face: align to the 512x512 FFHQ template, run GFPGAN on a crop of the original, match average brightness and colour
    to the original crop (no grey patch, not washed out), blend back with a soft skin-shaped mask.
    Hair (rest of the head) only gets fine detail fused in: per pixel the stronger of the
    upscaler's and GFPGAN's high frequencies, on the upscaler's own colour. hair_detail=0
    leaves hair untouched. Only a box around each face is touched. Returns (image, face_count).
    """
    import torch

    sh, sw = src_bgr.shape[:2]
    oh, ow = out_bgr.shape[:2]
    detector.setInputSize((sw, sh))
    _, found = detector.detect(src_bgr)
    if found is None:
        return out_bgr, 0

    # Two zones in the aligned 512x512 crop:
    #  - skin (brows to chin): full GFPGAN, tone matched to the original;
    #  - rest of the head (hair): only GFPGAN's fine detail, on top of the upscaler's own
    #    colour and tone. Using GFPGAN's hair outright would paint it smooth and leave a band.
    skin = np.zeros((512, 512), np.float32)
    cv2.ellipse(skin, (256, 318), (122, 150), 0, 0, 360, 1, -1)
    mask_hard = skin > 0.5
    skin = cv2.GaussianBlur(skin, (0, 0), 14)[:, :, None]
    mask = np.zeros((512, 512), np.float32)
    cv2.ellipse(mask, (256, 235), (205, 245), 0, 0, 360, 1, -1)
    # Fade to zero at the crop border: the 512 crop often cuts the head off, which would
    # otherwise leave a hard straight seam through the hair.
    yy, xx = np.mgrid[0:512, 0:512]
    edge = np.clip(np.minimum(np.minimum(xx, yy), np.minimum(511 - xx, 511 - yy)) / 56.0, 0, 1).astype(np.float32)
    mask = np.maximum(cv2.GaussianBlur(mask, (0, 0), 20) * edge, skin[:, :, 0])[:, :, None]
    corners = np.array([[0, 0], [512, 0], [512, 512], [0, 512]], np.float32)

    out = out_bgr.copy()
    for f in found:
        lm = f[4:14].reshape(5, 2).astype(np.float32) * np.array([ow / sw, oh / sh], np.float32)
        M, _ = cv2.estimateAffinePartial2D(lm, FACE_TEMPLATE, method=cv2.LMEDS)
        if M is None:
            continue
        crop = cv2.warpAffine(out_bgr, M, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
        # GFPGAN gets a crop of the ORIGINAL image, not of the upscaled one: GAN upscalers can
        # distort tiny eyes and mouths, and GFPGAN would then "repair" a wrong face.
        M_src, _ = cv2.estimateAffinePartial2D(lm / np.array([ow / sw, oh / sh], np.float32), FACE_TEMPLATE,
                                               method=cv2.LMEDS)
        # Lanczos + a little sharpening: GFPGAN guesses where tiny eyes look from this input, and a
        # soft bicubic input sent one eye sideways more often (tested on 6 degradations of a portrait).
        gin = cv2.warpAffine(src_bgr, M_src, (512, 512), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT101)
        gin = cv2.addWeighted(gin, 1.8, cv2.GaussianBlur(gin, (0, 0), 4), -0.8, 0)
        # Darker faces: GFPGAN returns a flat grey face. Lift the face to a brightness it handles,
        # run it, then take the lift back out in linear light so the original exposure returns.
        gain = skin_gain(gin, mask_hard)
        if gain > 1.0:
            gin = _lin_to_srgb(_srgb_to_lin(gin.astype(np.float32)) * gain).astype(np.uint8)
        x = torch.from_numpy(gin[:, :, ::-1].copy()).float().div(255).permute(2, 0, 1)[None]
        with torch.inference_mode():
            y = net((x - 0.5) / 0.5)
        r = np.ascontiguousarray(((y[0].clamp(-1, 1) + 1) / 2 * 255).permute(1, 2, 0).numpy()[:, :, ::-1])
        if gain > 1.0:
            r = _lin_to_srgb(_srgb_to_lin(r.astype(np.float32)) / gain).astype(np.float32)
        r_skin = match_tone(r, crop, mask_hard, exposure)
        if hair_detail > 0:
            # Fuse fine detail in brightness only: per pixel keep the stronger of the upscaler's and
            # GFPGAN's high-frequency, on top of the upscaler's own colour. (Fusing colour detail
            # too leaves thin orange/blue lines along the strands.)
            c_lab = cv2.cvtColor(crop.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
            g_lab = cv2.cvtColor(r.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
            lo = cv2.GaussianBlur(c_lab[:, :, 0], (0, 0), 4)
            hf_up = c_lab[:, :, 0] - lo
            hf_gf = hair_detail * (g_lab[:, :, 0] - cv2.GaussianBlur(g_lab[:, :, 0], (0, 0), 4))
            c_lab[:, :, 0] = lo + np.where(np.abs(hf_gf) > np.abs(hf_up), hf_gf, hf_up)
            r_hair = cv2.cvtColor(c_lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
            r = skin * r_skin + (1 - skin) * r_hair
            blend = mask
        else:
            r, blend = r_skin, skin

        # Warp back into a box around the face only (keeps RAM small on big images).
        Mi = cv2.invertAffineTransform(M)
        box = cv2.transform(corners[None], Mi)[0]
        x0, y0 = np.maximum(np.floor(box.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(box.max(0)).astype(int), [ow, oh])
        if x1 <= x0 or y1 <= y0:
            continue
        Mi = Mi.copy()
        Mi[:, 2] -= (x0, y0)
        rb = cv2.warpAffine(r, Mi, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        mb = cv2.warpAffine(blend, Mi, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)[:, :, None]
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = (mb * rb + (1 - mb) * roi).clip(0, 255).round().astype(np.uint8)
    return out, len(found)


def main():
    p = argparse.ArgumentParser(description="AI image upscaler (EDSR / FSRCNN / Real-ESRGAN)")
    p.add_argument("inputs", nargs="+", help="image files")
    p.add_argument("--scale", type=int, default=4, choices=[2, 3, 4])
    p.add_argument("--model", default="auto",
                   choices=["auto", "edsr", "fsrcnn", "realesrgan", "realesrgan-fast"])
    p.add_argument("--sharpen", default="auto", choices=["auto"] + list(SHARPEN),
                   help="unsharp mask after upscaling (auto: medium for EDSR/FSRCNN, light for Real-ESRGAN)")
    p.add_argument("--faces", action="store_true",
                   help="restore human faces with GFPGAN (needs setup.sh --faces)")
    p.add_argument("--face-exposure", type=float, default=-0.5,
                   help="with --faces: exposure of the restored skin in stops (default -0.5; 0 = as source, "
                        "-1 = darker). Contrast and colour are restored as it goes down")
    p.add_argument("--face-confidence", type=float, default=0.75,
                   help="with --faces: minimum detector score (0-1) to treat something as a face. Real faces "
                        "scored 0.83+ in tests, a suit collar 0.63. Lower it if a real face is missed")
    p.add_argument("--hair-detail", type=float, default=1.0,
                   help="with --faces: fine detail added to hair (1.0 default, 0 = skin only, up to ~2)")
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

    face_tools = None
    if a.faces:
        if not faces_ready(a.models):
            sys.exit("Face restoration not ready. Run: bash scripts/setup.sh --faces")
        from spandrel import ModelLoader
        fnet = ModelLoader().load_from_file(os.path.join(a.models, FACE_NET))
        fnet.eval()
        fdet = cv2.FaceDetectorYN.create(os.path.join(a.models, FACE_DET), "", (320, 320), a.face_confidence, 0.3, 5000)
        face_tools = (fnet, fdet)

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

        nfaces = None
        if face_tools:
            res, nfaces = restore_faces(face_tools[0], face_tools[1], np.ascontiguousarray(rgb),
                                        np.ascontiguousarray(np.array(out.convert("RGB"))[:, :, ::-1]),
                                        a.face_exposure, a.hair_detail)
            if nfaces:
                new = Image.fromarray(res[:, :, ::-1])
                if out.mode == "RGBA":
                    new.putalpha(out.getchannel("A"))
                out = new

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
        extra = "" if nfaces is None else f", faces={nfaces}"
        print(f"{f}: {im.size} -> {out.size} [{name}, sharpen={level}{extra}] -> {dst}")


if __name__ == "__main__":
    main()
