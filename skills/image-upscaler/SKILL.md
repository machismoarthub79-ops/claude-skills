---
name: image-upscaler
description: Upscale and sharpen images (2x/3x/4x) attached in chat or from a folder on the user's computer, using AI super-resolution (EDSR / FSRCNN) plus an unsharp mask.
---

# Image Upscaler

Upscale one or many images with AI super-resolution (OpenCV dnn_superres: EDSR / FSRCNN), then sharpen them with an unsharp mask. Keep replies short.

`SKILL_DIR` below means the folder this SKILL.md is in.

## Inputs
- **Attached in chat**: read by file name. Never edit the original, work on a copy.
- **Folder on computer**: stage the images where the script can run, upscale, then write results back next to the originals as `<name>_x<scale>.<ext>`. Never overwrite originals unless the user says so.
- If the images can't be reached: ask the user to attach them.

## Defaults (ask only if the user gave nothing and it matters)
- Scale: **4x** (also 2x, 3x).
- Output format: same as input. PNG keeps transparency.
- Model: auto. EDSR (best quality, slow on CPU) when input <= 0.5 MP; FSRCNN (fast) for bigger images. User can force `--model edsr|fsrcnn`.
- Sharpen: **medium** by default, applied after upscaling (and after any exact resize). `--sharpen none|light|medium|strong`. Use `light` for faces/skin or noisy/JPEG-artifact images, `strong` for text, line art, screenshots, logos. `none` if the user asks for no sharpening.
- Target size given instead of scale (e.g. "make it 4000px wide"): pick the smallest scale that reaches it, and pass `--width` / `--height` to Lanczos-resize to exact size.

## Setup (once per session)
```bash
bash SKILL_DIR/scripts/setup.sh            # all scales, models in ~/sr_models
bash SKILL_DIR/scripts/setup.sh ~/sr_models 4   # only the 4x models
```
Notes: OpenCV 5.x breaks `readModel` for these .pb files, so setup pins `<5`. Models come from raw.githubusercontent.com (github.com/.../raw may be blocked in sandboxes). The script fails loudly on a tiny (blocked) download.

## Run
```bash
python3 SKILL_DIR/scripts/upscale.py img1.png img2.jpg --scale 4 --out out
python3 SKILL_DIR/scripts/upscale.py photo.jpg --scale 2 --width 4000 --out out
python3 SKILL_DIR/scripts/upscale.py logo.png --scale 4 --sharpen strong --out out
```
Prints one line per image: `old size -> new size [model, sharpen=level] -> output path`.
If the user says the result looks over-sharpened (halos, crunchy noise) rerun with a lower level; too soft, go one level up.

## Speed guide (CPU)
- FSRCNN: a few seconds even for 2 MP input.
- EDSR: ~25 s for 300x200 at 4x; ~4 min for 840x560 at 3x or 4x; grows with pixel count. Tell the user rough wait time first, run in the foreground with a long timeout (10 min).
- Big image but user wants best quality: offer `--model edsr` with the wait estimate.

## Better quality option
If a Runway connector is available (`upscale_image` tool) and the user wants the best result (photos, faces), offer it in one line: it costs Runway credits. Use it only if the user says yes.

## Deliver
- Chat attachments: send the output files back to the user.
- Computer folder: write `<name>_x<scale>.<ext>` beside originals, say where in plain words.
- One line per image: old size -> new size, sharpen level. No long explanation.
