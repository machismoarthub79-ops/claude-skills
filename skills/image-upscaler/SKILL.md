---
name: image-upscaler
description: Upscale and sharpen images (2x/3x/4x) attached in chat or from a folder on the user's computer, using free AI super-resolution (Real-ESRGAN adds fine detail; EDSR / FSRCNN fallback) plus an unsharp mask.
---

# Image Upscaler

Upscale one or many images with free AI super-resolution, then sharpen with an unsharp mask. Keep replies short.
- **Real-ESRGAN** (PyTorch): also adds believable fine detail (fur, skin, fabric). Best for photos.
- **EDSR / FSRCNN** (OpenCV dnn_superres): restore only, no new detail. Lighter install, used when Real-ESRGAN is not set up.
- **GFPGAN** (`--faces`): rebuilds human faces (eyes, teeth, skin). Free, runs on CPU. Works on top of any model above.

`SKILL_DIR` below means the folder this SKILL.md is in.

## Inputs
- **Attached in chat**: read by file name. Never edit the original, work on a copy.
- **Folder on computer**: stage the images where the script can run, upscale, then write results back next to the originals as `<name>_x<scale>.<ext>`. Never overwrite originals unless the user says so.
- If the images can't be reached: ask the user to attach them.

## Defaults (ask only if the user gave nothing and it matters)
- Scale: **4x** (also 2x, 3x).
- Output format: same as input. PNG keeps transparency.
- Model: auto. If Real-ESRGAN is set up: `realesrgan` (best, ~70 s per 0.5 MP on CPU) when input <= 0.5 MP, `realesrgan-fast` (~5 s) for bigger. If not: EDSR (slow) <= 0.5 MP, FSRCNN (fast) above. User can force `--model realesrgan|realesrgan-fast|edsr|fsrcnn`.
- "Add more detail / minor details / make it look real": use Real-ESRGAN (run setup with `--realesrgan` if needed). Tell the user the added texture is invented, so not for evidence, documents or ID photos.
- Faces: add `--faces` when the image has people and the user wants faces fixed, restored, "less blurry/waxy", or sharper. If the user says faces look too bright/overexposed or too dark, change `--face-exposure` (stops; default -0.5; 0 = as source, -1 = darker, +0.3 = brighter). Contrast and colour are restored automatically as it goes down. Skin is replaced by GFPGAN; hair only gets fine strand detail fused in (`--hair-detail`, default 1.0; 0 = leave hair alone, up to ~2 = more). If hair still looks low-res, use `--model realesrgan` (best base) and raise `--hair-detail`. Not for pets or non-face images (it does nothing there, output stays identical). `--faces` can miss upside-down or strongly turned faces (then nothing is changed) and, rarely, mistake a face-like object for a face; if so adjust `--face-confidence` (default 0.75). Tested on one portrait plus synthetic variants, so do not promise it works on every photo. If a face is tiny (under ~80 px wide in the source) warn that its eye direction is a guess and may look wrong; if the user says an eye looks off, rerun without `--faces` or suggest a larger source. Say once that the rebuilt face is an AI guess and may differ from the real person, so not for ID photos, evidence or documents.
- Sharpen: `auto` by default = **medium** for EDSR/FSRCNN, **light** for Real-ESRGAN (already crisp), applied after upscaling and any exact resize. `--sharpen none|light|medium|strong`. Use `light` for faces/skin or noisy/JPEG-artifact images, `strong` for text, line art, screenshots, logos. `none` if the user asks for no sharpening.
- Target size given instead of scale (e.g. "make it 4000px wide"): pick the smallest scale that reaches it, and pass `--width` / `--height` to Lanczos-resize to exact size.

## Setup (once per session)
```bash
bash SKILL_DIR/scripts/setup.sh            # all scales, models in ~/sr_models
bash SKILL_DIR/scripts/setup.sh ~/sr_models 4   # only the 4x models
bash SKILL_DIR/scripts/setup.sh --realesrgan     # + free Real-ESRGAN (PyTorch ~4 GB pip, ~70 MB weights, a few min)
bash SKILL_DIR/scripts/setup.sh --faces          # + free GFPGAN face restoration (~350 MB weights, shares PyTorch)
bash SKILL_DIR/scripts/setup.sh --realesrgan --faces   # both
```
Real-ESRGAN and faces are opt-in because of the PyTorch size. Offer them in one line when the user wants more detail or better faces; do not install silently. Everything is free, no API key.
Notes: OpenCV 5.x breaks `readModel` for these .pb files, so setup pins `<5`. Models come from raw.githubusercontent.com (github.com/.../raw may be blocked in sandboxes). The script fails loudly on a tiny (blocked) download.

## Run
```bash
python3 SKILL_DIR/scripts/upscale.py img1.png img2.jpg --scale 4 --out out
python3 SKILL_DIR/scripts/upscale.py photo.jpg --scale 2 --width 4000 --out out
python3 SKILL_DIR/scripts/upscale.py logo.png --scale 4 --sharpen strong --out out
python3 SKILL_DIR/scripts/upscale.py cat.jpg --model realesrgan --out out    # adds fine detail
python3 SKILL_DIR/scripts/upscale.py portrait.jpg --scale 4 --faces --out out   # restores faces too
```
Prints one line per image: `old size -> new size [model, sharpen=level, faces=N] -> output path` (`faces=` only with `--faces`).
If the user says the result looks over-sharpened (halos, crunchy noise) rerun with a lower level; too soft, go one level up.

## Speed guide (CPU)
- Real-ESRGAN (4 cores): `realesrgan-fast` ~5 s, `realesrgan` ~72 s for 740x673 at 4x. GAN models are native 4x; 2x/3x are resized down from that.
- GFPGAN faces: about 1-3 s per face on top of the upscale. First use loads a 350 MB model.
- FSRCNN: a few seconds even for 2 MP input.
- EDSR: ~25 s for 300x200 at 4x; ~4 min for 840x560 at 3x or 4x; grows with pixel count. Tell the user rough wait time first, run in the foreground with a long timeout (10 min).
- Big image but user wants best quality: offer `--model edsr` with the wait estimate.

## Better quality option
Real-ESRGAN and `--faces` are the free routes for detail and faces. Only if the user still wants more, and a Runway connector is available (`upscale_image` tool), offer it in one line: it costs Runway credits. Use it only if the user says yes.

## Deliver
- Chat attachments: send the output files back to the user.
- Computer folder: write `<name>_x<scale>.<ext>` beside originals, say where in plain words.
- One line per image: old size -> new size, sharpen level. No long explanation.
