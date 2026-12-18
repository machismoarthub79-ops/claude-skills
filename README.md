# claude-skills

Reusable [Claude](https://claude.ai) skills. Each skill lives in its own folder under `skills/`, with a `SKILL.md` and any scripts it needs.

## Skills

| Skill | What it does |
|-------|--------------|
| [image-upscaler](skills/image-upscaler) | Upscale images 2x / 3x / 4x with AI super-resolution (EDSR / FSRCNN via OpenCV). Keeps transparency, can hit an exact width or height. |
| [caveman-talk](skills/caveman-talk) | Terse caveman-style replies that cut output tokens. Code, paths, numbers and tech terms stay exact. |

## Install

### Claude Code

Copy the skill folder into your personal skills folder or into a project:

```bash
git clone https://github.com/machismoarthub79-ops/claude-skills
cp -r claude-skills/skills/image-upscaler ~/.claude/skills/          # all projects
# or
cp -r claude-skills/skills/image-upscaler <your-project>/.claude/skills/   # one project
```

### claude.ai / Claude app

Zip the skill folder, then upload it as a skill in Settings (if your plan or organization allows custom skills):

```bash
cd claude-skills/skills
zip -r image-upscaler.zip image-upscaler
```

## image-upscaler

### Use

Attach images in chat or point Claude at a folder, then ask, for example:

- "upscale this image to 4x"
- "upscale all photos in this folder 2x"
- "make this 4000px wide"
- "upscale and sharpen this logo strongly"

Or run the scripts yourself:

```bash
bash skills/image-upscaler/scripts/setup.sh          # install deps + download models to ~/sr_models
bash skills/image-upscaler/scripts/setup.sh --realesrgan   # optional: also add the free Real-ESRGAN models (adds fine detail)
bash skills/image-upscaler/scripts/setup.sh --faces        # optional: also add free GFPGAN face restoration
python3 skills/image-upscaler/scripts/upscale.py photo.png --scale 4 --out out
```

Options:

| Flag | Default | Meaning |
|------|---------|---------|
| `--scale` | `4` | `2`, `3` or `4` |
| `--model` | `auto` | `realesrgan` (adds fine detail, best), `realesrgan-fast` (~15x faster), `edsr` (restores only, slow), `fsrcnn` (fast). `auto` = best model up to 0.5 MP, fast model above; uses Real-ESRGAN if installed, else EDSR/FSRCNN |
| `--faces` | off | find human faces and rebuild them with GFPGAN (eyes, teeth, skin). Needs `setup.sh --faces`. Prints `faces=N` per image |
| `--face-confidence` | `0.75` | with `--faces`: minimum detector score to count as a face. Real faces scored 0.83+ in tests, a suit collar 0.63. Lower it if a real face is missed |
| `--hair-detail` | `1.0` | with `--faces`: fine detail added to hair. `0` = skin only, up to about `2` = stronger |
| `--face-exposure` | `-0.5` | with `--faces`: exposure of the restored skin in stops. `0` = as the source, `-1` = darker, positive = brighter. Contrast and colour are restored as it goes down, so skin does not turn ashy. Use it if faces look too bright or too dark |
| `--out` | `out` | output folder; files are named `<name>_x<scale>.<ext>` |
| `--width` / `--height` | none | resize to an exact size after upscaling (keeps ratio if only one is set) |
| `--sharpen` | `auto` | unsharp mask after upscaling: `none`, `light`, `medium`, `strong` (text, line art, logos). `auto` = `medium` for EDSR/FSRCNN, `light` for Real-ESRGAN (it is already crisp) |
| `--models` | `~/sr_models` | folder holding the `.pb` model files |

### Sample

[Input](docs/image-upscaler/cat-original.jpg): a 740x673 JPEG. Output: 2960x2692 (4x, EDSR, default `medium` sharpen), in about 2.5 minutes on CPU.

Face crop, plain bicubic 4x enlargement (left) vs. image-upscaler 4x + `medium` sharpen (right):

![Bicubic 4x vs image-upscaler 4x with medium sharpen](docs/image-upscaler/cat-before-after.jpg)

Same crop at each `--sharpen` level: `none` | `light` | `medium` | `strong`. `strong` adds halos around the ears on a photo like this, so keep it for text, logos and line art.

![Sharpen levels none, light, medium, strong](docs/image-upscaler/cat-sharpen-levels.jpg)

### Adding fine detail (Real-ESRGAN)

EDSR and FSRCNN only sharpen what is already in the photo. Real-ESRGAN is a free AI model that also paints in believable fine detail (fur strands, skin, fabric), so it looks much better on photos. Same 740x673 cat, left to right: EDSR + `medium`, `realesrgan-fast` (5 s), `realesrgan` (72 s):

![EDSR vs Real-ESRGAN fast vs Real-ESRGAN](docs/image-upscaler/cat-models.jpg)

Note: the added texture is invented, not recovered. Fine for looks, not for evidence, documents or ID photos. Real-ESRGAN runs on CPU, no credits and no API key. `setup.sh --realesrgan` installs PyTorch (about 4 GB of pip packages, because PyPI builds bundle CUDA) and two weight files (about 70 MB) from GitHub releases.

### Face restoration (GFPGAN)

Plain upscalers turn small or blurry faces into wax. `--faces` finds each human face (OpenCV YuNet detector), rebuilds it with the free GFPGAN v1.4 model, then blends it back in two zones. Skin gets the full GFPGAN result, matched to the original average brightness and colour, with a half-stop exposure drop (plus restored contrast and colour) so bright flash portraits are not overexposed. Hair only gets GFPGAN's fine strand detail fused into the upscaler's own hair (brightness detail only, per pixel the stronger of the two), so it keeps its colour and does not turn smooth, smeared or get coloured fringes. GFPGAN is fed a crop of your original image, not of the upscaled one, because GAN upscalers can distort tiny eyes and GFPGAN would then repair a wrong face. Images without faces are left exactly as they were. Left: `realesrgan` alone (note the distorted eyes). Right: with `--faces` (test photo: 256x256 JPEG of a public-domain NASA portrait, 4x):

![Real-ESRGAN alone vs with --faces](docs/image-upscaler/face-before-after.jpg)

```bash
bash skills/image-upscaler/scripts/setup.sh --faces        # PyTorch (shared with Real-ESRGAN) + GFPGAN ~350 MB + detector ~230 KB
python3 skills/image-upscaler/scripts/upscale.py portrait.jpg --scale 4 --faces --out out
```

GFPGAN is given a sharpened crop of your original (not of the upscaled image), which kept both eyes looking the same way in my tests. Dark or underexposed faces are lifted to a brightness GFPGAN handles (it outputs a flat grey face below roughly L 100) and then returned to the original exposure.

**Known limits:** faces turned upside down or very sideways may not be detected (the face is then left as the upscaler made it). Very small faces (under roughly 80 px wide in the source) are the weak spot: the eyes are only a few pixels, so the model guesses where they look, and one can still end up looking sideways. Use a larger source for those, or leave `--faces` off.

The rebuilt face is the model's best guess, so eyes, teeth and skin can differ from the real person. Fine for looks, not for ID photos, evidence or documents. Works with any `--model`. About 1-3 s per face on CPU.

### Requirements

- Python 3.9+
- `opencv-contrib-python-headless<5` and `pillow` (installed by `setup.sh`). OpenCV 5.x can't load these model files.
- Network access to `raw.githubusercontent.com` for the one-time model download (EDSR ~38 MB per scale). With `--realesrgan` or `--faces` also `github.com` release downloads, `media.githubusercontent.com` (face detector) and PyPI.

### Speed (CPU)

- FSRCNN: a few seconds per image.
- EDSR: about 4 minutes for an 840x560 image at 4x. Time grows with pixel count.
- Real-ESRGAN: `realesrgan-fast` about 5 s and `realesrgan` about 72 s for 740x673 at 4x (4 cores). Big images are processed in tiles, so RAM stays flat.

### Credits

Model weights are downloaded at setup time, not stored in this repo:

- EDSR: [Saafke/EDSR_Tensorflow](https://github.com/Saafke/EDSR_Tensorflow)
- FSRCNN: [Saafke/FSRCNN_Tensorflow](https://github.com/Saafke/FSRCNN_Tensorflow)

Check those repos for their license terms before redistributing the models.

## caveman-talk

### Use

Say "talk like a caveman" or "caveman mode" (or set it as a standing preference). Say "ultra" for extra abbreviation, "normal talk" to stop.

### What it does

- Answer first: no preamble, recap or filler.
- Drops articles, hedges and pleasantries; uses fragments and symbols (`→`, `=`, `+`).
- Keeps code, commands, paths, errors, numbers and tech terms unchanged.
- Switches to full clarity for safety warnings and irreversible steps.

## License

[MIT](LICENSE)
