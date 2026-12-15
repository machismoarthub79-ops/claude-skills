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
python3 skills/image-upscaler/scripts/upscale.py photo.png --scale 4 --out out
```

Options:

| Flag | Default | Meaning |
|------|---------|---------|
| `--scale` | `4` | `2`, `3` or `4` |
| `--model` | `auto` | `edsr` (best, slow), `fsrcnn` (fast), `auto` = EDSR up to 0.5 MP, FSRCNN above |
| `--out` | `out` | output folder; files are named `<name>_x<scale>.<ext>` |
| `--width` / `--height` | none | resize to an exact size after upscaling (keeps ratio if only one is set) |
| `--sharpen` | `medium` | unsharp mask after upscaling: `none`, `light` (faces, noisy photos), `medium`, `strong` (text, line art, logos) |
| `--models` | `~/sr_models` | folder holding the `.pb` model files |

### Sample

[Input](docs/image-upscaler/cat-original.jpg): a 740x673 JPEG. Output: 2960x2692 (4x, EDSR, default `medium` sharpen), in about 2.5 minutes on CPU.

Face crop, plain bicubic 4x enlargement (left) vs. image-upscaler 4x + `medium` sharpen (right):

![Bicubic 4x vs image-upscaler 4x with medium sharpen](docs/image-upscaler/cat-before-after.jpg)

Same crop at each `--sharpen` level: `none` | `light` | `medium` | `strong`. `strong` adds halos around the ears on a photo like this, so keep it for text, logos and line art.

![Sharpen levels none, light, medium, strong](docs/image-upscaler/cat-sharpen-levels.jpg)

### Requirements

- Python 3.9+
- `opencv-contrib-python-headless<5` and `pillow` (installed by `setup.sh`). OpenCV 5.x can't load these model files.
- Network access to `raw.githubusercontent.com` for the one-time model download (EDSR ~38 MB per scale).

### Speed (CPU)

- FSRCNN: a few seconds per image.
- EDSR: about 4 minutes for an 840x560 image at 4x. Time grows with pixel count.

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
