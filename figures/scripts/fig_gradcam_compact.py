# Compact Grad-CAM figure for the paper: takes the FIRST row (highest-scoring true alarm) of the two Step 4c pictures
# and stacks them (ShanghaiTech on top, UCF-Crime below).
# INPUT : shanghaitech_gradcam_examples.png and ucf_crime_gradcam_examples.png  (Step 4c notebook output)
# OUTPUT: fig_gradcam_compact.png  (upload this to Overleaf)
# Usage : python fig_gradcam_compact.py            (files next to the script)   or   IN_DIR=path python fig_gradcam_compact.py
# The first row is found by scanning the picture for the first big image block and the text lines above it (works for any frame shape).
import os
import numpy as np
from PIL import Image
D = os.environ.get("IN_DIR", ".")

def bands(mask):
    """runs of True in a 1-D boolean array -> list of (start, end)"""
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None: s = i
        if not v and s is not None: out.append((s, i)); s = None
    if s is not None: out.append((s, len(mask)))
    return out

def first_row(path):
    im = Image.open(path).convert("RGB"); a = np.asarray(im); H, W = a.shape[:2]
    ink = (a < 235).any(2); frac = ink.mean(1)                       # share of non-white pixels per pixel row
    # 1) first big image block (many non-white pixels per row); tiny gaps inside it are closed
    big = frac > 0.40
    blocks = [b for b in bands(np.convolve(big, np.ones(9) / 9, mode="same") > 0.5) if b[1] - b[0] > 0.04 * H]
    img_top, img_bot = blocks[0]
    # 2) text bands (frame titles, row description) above that block; the picture title at the very top is skipped
    txt = [b for b in bands(frac[:img_top] > 0.0005) if b[0] > 0.065 * H]
    y0 = (txt[0][0] if txt else img_top) - 8
    y1 = img_bot + 6
    return im.crop((0, max(0, y0), W, min(H, y1)))

a = first_row(os.path.join(D, "shanghaitech_gradcam_examples.png")); b = first_row(os.path.join(D, "ucf_crime_gradcam_examples.png"))
gap = 24; out = Image.new("RGB", (max(a.width, b.width), a.height + b.height + gap), "white")
out.paste(a, (0, 0)); out.paste(b, (0, a.height + gap)); out.save("fig_gradcam_compact.png", dpi=(160, 160)); print("saved fig_gradcam_compact.png", out.size)
