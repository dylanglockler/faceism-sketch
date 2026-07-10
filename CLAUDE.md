# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Single-script tool (`animate_sketch.py`) that turns a static line-art sketch (PNG/JPG) into a video that looks like the drawing is being progressively hand-drawn. Output is a `<name>_animated.mp4` (or `.avi`) next to the input. `cheech.png` → `cheech_animated.mp4` is the working example in the repo.

## Environment & Commands

Dependencies (`opencv-python`, `numpy`) live in `venv/` — there is no `requirements.txt`. Use the venv's interpreter directly:

```bash
# Run
venv/bin/python animate_sketch.py cheech.png
venv/bin/python animate_sketch.py cheech.png --duration 14 --threshold 100 --dilate 1

# Recreate the venv from scratch if needed
python3 -m venv venv && venv/bin/pip install opencv-python numpy
```

There are no tests, linter, or build step — verification is visual (inspect the rendered video).

## How the animation works

The single-file pipeline in `animate_sketch()` (no drawing engine — it's a per-pixel reveal):

1. **Background detection** (`detect_background`) — samples the four corners and takes the per-channel median as the canvas fill color. Assumes the sketch has a clean, uniform border.
2. **Ink mask** (`make_ink_mask`) — inverse binary threshold: pixels darker than `--threshold` (0-255) become "ink". Higher threshold = more pixels captured as ink.
3. **Optional dilation** (`dilate_mask`) — `--dilate N` thickens strokes by N px, filling the new area with the median ink color.
4. **Reveal ordering** (`build_pixel_reveal_order`) — this is the core trick. Every ink pixel is sorted by Euclidean distance from a *face center* (`FACE_CX_FRAC`, `FACE_CY_FRAC` = 50%/40% of the image), plus Gaussian jitter (`jitter_frac`) so the reveal radiates outward organically instead of as a perfect circular wipe. Uses a fixed RNG seed (42) — output is deterministic.
5. **Frame rendering** — reveals `total_pixels / total_frames` pixels per frame onto the background canvas, then holds the finished image for `HOLD_FRAMES` frames.
6. **Codec fallback** (`open_writer`) — tries `avc1`/`mp4v` (.mp4) then `MJPG` (.avi), picking the first the platform's OpenCV can open. The output extension therefore depends on which codec succeeds.

## Tuning notes

- Tuning constants (`DEFAULT_DURATION`, `DEFAULT_FPS`, `LINE_THRESHOLD`, `HOLD_FRAMES`, `FACE_C*_FRAC`) are module-level at the top of the file; the CLI overrides duration/fps/threshold/dilate.
- `FACE_CX_FRAC`/`FACE_CY_FRAC` are hardcoded for a centered portrait — adjust them (or expose as args) if the subject's focal point sits elsewhere, since the whole reveal radiates from that point.
