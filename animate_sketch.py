#!/usr/bin/env python3
"""
animate_sketch.py — Sketch Drawing Animation Generator
------------------------------------------------------
Converts a line-art sketch into a video that looks like an invisible hand is
drawing it stroke by stroke, starting from the face (nose/eyes) and working out.

How it works (unlike a radial pixel-fade, this simulates real strokes):
    1. Threshold the image into an "ink" mask.
    2. Distance-transform the mask  -> local stroke half-width at every pixel.
    3. Skeletonize the mask         -> 1-px centerlines of every stroke.
    4. Trace the skeleton graph     -> ordered polylines (strokes), split at
                                       endpoints and junctions.
    5. Order strokes center-out and animate a "pen" travelling along each one,
       stamping a disk of the local stroke width (clipped to the mask) behind it.

Usage:
    python animate_sketch.py sketch.png
    python animate_sketch.py sketch.png --duration 14 --threshold 100 --no-pen

Requirements:
    pip install opencv-python numpy scikit-image
"""

import cv2
import numpy as np
import argparse
import sys
import os
from skimage.morphology import skeletonize


# ─── CONFIG ───────────────────────────────────────────────────────────────────

DEFAULT_DURATION    = 7    # seconds
DEFAULT_FPS         = 30
LINE_THRESHOLD      = 80    # pixels darker than this become ink (raise to capture more)
DEFAULT_DILATE      = 0     # stroke expansion in pixels (0 = off, try 1-2)
HOLD_FRAMES         = 45    # freeze frames at end on the completed drawing

# Where the nose/eyes sit as a fraction of image size. Drawing starts here.
FACE_CX_FRAC = 0.50
FACE_CY_FRAC = 0.40

# How strongly stroke order is pulled toward the face center vs. staying local.
# 0 = pure "draw whatever is nearest the pen" (very organic, can wander);
# higher = stronger inside-out drift (too high looks like a radial wipe).
CENTER_BIAS = 0.4


# ─── HELPERS ──────────────────────────────────────────────────────────────────

def detect_background(img):
    h, w = img.shape[:2]
    corners = [img[0,0], img[0,w-1], img[h-1,0], img[h-1,w-1]]
    return tuple(int(np.median([c[i] for c in corners])) for i in range(3))


def make_ink_mask(img, threshold):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    return mask


def dilate_mask(img, mask, px):
    """Thicken strokes by px pixels. Returns updated img and mask."""
    if px <= 0:
        return img, mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px*2+1, px*2+1))
    dilated = cv2.dilate(mask, kernel)
    ink_pixels = img[mask > 0]
    ink_color = tuple(int(np.median(ink_pixels[:, i])) for i in range(3)) if len(ink_pixels) else (20,20,20)
    bold_img = img.copy()
    new_area = (dilated > 0) & (mask == 0)
    bold_img[new_area] = ink_color
    return bold_img, dilated


# 8-connected neighbour offsets, ordered so straight steps are preferred first.
_N8 = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]


def trace_skeleton(skel):
    """
    Decompose a 1-px skeleton into ordered strokes.

    A stroke is a list of (y, x) points a pen could draw in one continuous
    motion. Paths are split at endpoints (degree 1) and junctions (degree >= 3);
    the leftover degree-2 pixels form closed loops (e.g. an eye or the head
    outline) and are captured last.

    Returns a list of strokes (each a list of (y, x) int tuples).
    """
    pts = set((int(y), int(x)) for y, x in np.argwhere(skel))

    def neighbors(p):
        y, x = p
        return [(y+dy, x+dx) for dy, dx in _N8 if (y+dy, x+dx) in pts]

    deg = {p: len(neighbors(p)) for p in pts}
    used = set()          # undirected edges consumed, stored as both (a,b) and (b,a)
    strokes = []

    def walk(a, b):
        """Follow a chain from node `a` through `b` until the next node."""
        path = [a, b]
        used.add((a, b)); used.add((b, a))
        while deg[b] == 2:
            nxt = [q for q in neighbors(b) if (b, q) not in used]
            if not nxt:
                break
            c = nxt[0]
            used.add((b, c)); used.add((c, b))
            path.append(c)
            b = c
        return path

    # 1) Every segment that touches a node (endpoint or junction).
    for p in [p for p in pts if deg[p] != 2]:
        for nb in neighbors(p):
            if (p, nb) not in used:
                strokes.append(walk(p, nb))

    # 2) Whatever is left is a pure loop with no endpoints/junctions.
    for p in pts:
        for nb in neighbors(p):
            if (p, nb) not in used:
                strokes.append(walk(p, nb))

    return strokes


def order_strokes(strokes, img_h, img_w):
    """
    Order strokes so the drawing reads like a hand at work: begin at the face
    (eyes/nose), then draw one region at a time — the pen moving to the nearest
    unvisited stroke — instead of sweeping every radius at once.

    This is a greedy nearest-neighbour walk starting from the face center. A mild
    pull toward the center (CENTER_BIAS) keeps progress drifting outward rather
    than wandering. Each stroke is entered from whichever end is nearer the pen.
    """
    if not strokes:
        return strokes

    fcx = img_w * FACE_CX_FRAC
    fcy = img_h * FACE_CY_FRAC

    # (x, y) of each stroke's two ends, and its closest approach to the center.
    head = np.array([[st[0][1],  st[0][0]]  for st in strokes], dtype=float)
    tail = np.array([[st[-1][1], st[-1][0]] for st in strokes], dtype=float)
    center_key = np.array([min((p[1]-fcx)**2 + (p[0]-fcy)**2 for p in st) ** 0.5
                           for st in strokes])

    remaining = np.ones(len(strokes), dtype=bool)
    order = []
    pen = np.array([fcx, fcy])

    for _ in range(len(strokes)):
        idx = np.where(remaining)[0]
        d_head = np.hypot(head[idx, 0] - pen[0], head[idx, 1] - pen[1])
        d_tail = np.hypot(tail[idx, 0] - pen[0], tail[idx, 1] - pen[1])
        cost = np.minimum(d_head, d_tail) + CENTER_BIAS * center_key[idx]
        pos = int(np.argmin(cost))
        k = int(idx[pos])

        st = strokes[k]
        if d_tail[pos] < d_head[pos]:      # enter from the nearer end
            st = st[::-1]
        order.append(st)
        pen = np.array([st[-1][1], st[-1][0]])   # pen now rests at the far end
        remaining[k] = False

    return order


def open_writer(output_path, fps, w, h):
    for codec, ext in [('avc1', '.mp4'), ('mp4v', '.mp4'), ('MJPG', '.avi')]:
        path = os.path.splitext(output_path)[0] + ext
        # macOS AVFoundation refuses to overwrite ("Cannot Save"), so clear it first.
        if os.path.exists(path):
            os.remove(path)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
        if writer.isOpened():
            print(f"Codec: {codec}  →  {path}")
            return writer, path
        writer.release()
    return None, None


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def animate_sketch(input_path, output_path, duration, fps, threshold, dilate_px, pen):
    print(f"\nLoading: {input_path}")
    img = cv2.imread(input_path)
    if img is None:
        print(f"ERROR: Cannot load '{input_path}'"); sys.exit(1)

    h, w = img.shape[:2]
    print(f"Size: {w}×{h}")

    bg_color = detect_background(img)
    print(f"Background (BGR): {bg_color}")

    mask = make_ink_mask(img, threshold)
    print(f"Ink pixels: {np.sum(mask > 0):,}  (threshold={threshold})")

    if dilate_px > 0:
        img, mask = dilate_mask(img, mask, dilate_px)
        print(f"After dilation ({dilate_px}px): {np.sum(mask > 0):,} ink pixels")

    # Local stroke half-width at every pixel; used to repaint full stroke width.
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

    print("Skeletonizing strokes...")
    skel = skeletonize(mask > 0)

    print("Tracing skeleton into strokes...")
    strokes = trace_skeleton(skel)
    strokes = order_strokes(strokes, h, w)
    print(f"Strokes: {len(strokes):,}")

    # Flatten into a single ordered pen path with a per-point stroke radius.
    # Taper the width at BOTH ends of each stroke (thin → full → thin) so strokes
    # look like real pen/brush pressure and terminate in a point instead of a
    # round blob. The final pixel-perfect copy restores any width lost at joins.
    seq_y, seq_x, seq_r = [], [], []
    for st in strokes:
        n = len(st)
        radii = [dist[y, x] for (y, x) in st]
        rmax = max(radii) if radii else 1.0
        # Taper length scales with thickness, but is capped at half the stroke so
        # the middle always reaches full width mid-animation. Without the cap,
        # compact fills (pupils, nostrils) stay thin and only pop solid at the end.
        ramp = min(max(2, int(round(rmax * 2))), max(1, n // 2))
        for i, (y, x) in enumerate(st):
            taper = min((i + 1) / ramp, (n - i) / ramp, 1.0)
            seq_y.append(y); seq_x.append(x)
            seq_r.append(max(1, int(round(radii[i] * taper))))
    seq_y = np.array(seq_y); seq_x = np.array(seq_x); seq_r = np.array(seq_r)
    total_pts = len(seq_y)
    print(f"Pen path length: {total_pts:,} points")

    if total_pts == 0:
        print("ERROR: No strokes found (try raising --threshold)."); sys.exit(1)

    if output_path is None:
        output_path = os.path.splitext(input_path)[0] + "_animated.mp4"

    out, output_path = open_writer(output_path, fps, w, h)
    if out is None:
        print("ERROR: No usable video codec found."); sys.exit(1)

    total_frames = int(duration * fps)
    pts_per_frame = total_pts / total_frames
    canvas = np.full((h, w, 3), bg_color, dtype=np.uint8)
    reveal = np.zeros((h, w), dtype=np.uint8)   # disks stamped by the pen so far

    print(f"Rendering {total_frames} frames ({duration}s @ {fps}fps)...")

    idx = 0
    for frame_i in range(total_frames):
        target = int(round((frame_i + 1) * pts_per_frame))
        while idx < target and idx < total_pts:
            cv2.circle(reveal, (int(seq_x[idx]), int(seq_y[idx])), int(seq_r[idx]), 255, -1)
            idx += 1

        # Show ink only where a stamped disk overlaps the real strokes.
        visible = cv2.bitwise_and(reveal, mask)
        canvas[visible > 0] = img[visible > 0]

        frame = canvas
        if pen and idx > 0:
            frame = canvas.copy()
            px, py = int(seq_x[idx - 1]), int(seq_y[idx - 1])
            cv2.circle(frame, (px, py), 7, (70, 70, 70), 1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 2, (30, 30, 30), -1, cv2.LINE_AA)
        out.write(frame)

        if frame_i % fps == 0:
            pct = int(100 * idx / total_pts)
            print(f"  {frame_i//fps}s / {duration}s  ({pct}% drawn)", end="\r")

    # Guarantee the final image is pixel-perfect to the original (no gaps).
    canvas[mask > 0] = img[mask > 0]
    for _ in range(HOLD_FRAMES):
        out.write(canvas)

    out.release()
    print(f"\nDone. Saved to: {output_path}\n")


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Animate a sketch to look hand-drawn.")
    p.add_argument("input",  help="Sketch image path (PNG, JPG…)")
    p.add_argument("--output",    "-o", default=None)
    p.add_argument("--duration",  "-d", type=float, default=DEFAULT_DURATION,
                   help=f"Video length in seconds (default {DEFAULT_DURATION})")
    p.add_argument("--fps",             type=int,   default=DEFAULT_FPS)
    p.add_argument("--threshold", "-t", type=int,   default=LINE_THRESHOLD,
                   help=f"Ink threshold 0-255, higher=more ink (default {LINE_THRESHOLD})")
    p.add_argument("--dilate",          type=int,   default=DEFAULT_DILATE,
                   help=f"Stroke boldness expansion in px (default {DEFAULT_DILATE})")
    p.add_argument("--pen", action=argparse.BooleanOptionalAction, default=False,
                   help="Draw a moving pen-tip cursor (default off; use --pen to show)")
    args = p.parse_args()
    animate_sketch(args.input, args.output, args.duration, args.fps,
                   args.threshold, args.dilate, args.pen)
