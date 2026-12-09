# Compact version of Figure 5 (explanation examples): keeps a true alarm, a false alarm and a missed anomaly,
# removes the empty space between rows, enlarges the row titles and adds a colour legend for the box colours.
# INPUT : shanghaitech_examples.png (Step 4b notebook output, 4 rows x 4 frames)   OUTPUT: fig_examples_compact.png
# Usage : python fig_examples_compact.py   (file next to the script)   or   IN_DIR=path python fig_examples_compact.py
import os
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors

D = os.environ.get("IN_DIR", ".")
im = Image.open(os.path.join(D, "shanghaitech_examples.png")).convert("RGB"); W, H = im.size
# frame blocks of the 4x4 grid, as fractions of the picture (same layout for every Step 4b run with 4 rows)
XS = [(0.010, 0.250), (0.257, 0.497), (0.503, 0.743), (0.750, 0.990)]
YS = [(0.138, 0.265), (0.373, 0.501), (0.609, 0.737), (0.846, 0.973)]
ROWS = [  # (row index in the Step 4b picture, title, frame numbers)
    (1, "(a) True alarm, clip 01_0051: score +5.65 (scene +1.76, objects +8.15); key object: track 23, +1.49", [134, 268, 291, 313]),
    (2, "(b) False alarm, clip 10_009: score +3.01 (scene +2.96, objects +4.34); key object: track 35, +2.06", [166, 208, 333, 500]),
    (3, "(c) Missed anomaly, clip 01_0141: score $-$4.19 (scene $-$1.02, objects +1.09); key object: track 3, +0.95", [20, 124, 187, 249]),
]
plt.rcParams.update({"font.family": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "font.size": 8})
fw = 7.0; fh_frame = fw / 4 * (YS[0][1] - YS[0][0]) * H / ((XS[0][1] - XS[0][0]) * W)
fig = plt.figure(figsize=(fw, 3 * (fh_frame + 0.27) + 0.50))
n = len(ROWS); rowh = fh_frame + 0.27; total = fig.get_figheight()
for r, (ri, title, frames) in enumerate(ROWS):
    top = total - r * rowh
    fig.text(0.004, (top - 0.13) / total, title, fontsize=7.6, va="center", ha="left")
    for k in range(4):
        x0, x1 = XS[k]; y0, y1 = YS[ri]
        crop = im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))
        ax = fig.add_axes([0.004 + k * 0.2495, (top - 0.27 - fh_frame) / total, 0.2455, fh_frame / total])
        ax.imshow(crop); ax.axis("off"); ax.text(0.02, 0.96, f"frame {frames[k]}", transform=ax.transAxes, fontsize=6.5, va="top", color="white",
                                                  bbox=dict(fc="black", ec="none", alpha=0.55, pad=1.2))
cax = fig.add_axes([0.30, 0.27 / total, 0.40, 0.07 / total])
cb = fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(-1, 1), cmap="RdBu_r"), cax=cax, orientation="horizontal"); cb.set_ticks([-1, 0, 1])
cb.set_ticklabels(["towards normal", "no effect", "towards anomaly"]); cb.ax.tick_params(labelsize=6.5, length=2)
fig.savefig("fig_examples_compact.png", dpi=300); print("saved fig_examples_compact.png", fig.get_size_inches())
