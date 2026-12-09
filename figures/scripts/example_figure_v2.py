# Drop-in replacement for example_figure() in step4b_explain.py (same arguments, same call).
# Bigger frames (3 per row instead of 4), saturated red/blue boxes, readable labels, a legend, and short row titles.
def example_figure(tag, title, P, E, y, picks, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    rows = [(kind, i) for kind, i in picks]
    if not rows: return
    RED, BLUE = "#e41a1c", "#1f5fff"
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.2, 1.62 * len(rows) + 0.55))
    axes = np.atleast_2d(axes)
    for r, (kind, i) in enumerate(rows):
        c = clip_slices(P, i); e = E[i]; sgn = 1 if e["score"] > 0 else -1
        order = np.sort(np.argsort(-(sgn * e["d_frame"]))[:3])                    # the 3 most influential frames
        frames = read_frames(tag, str(P["names"][i]), [int(c["sfi"][f]) for f in order])
        vmax = max(1e-6, np.abs(e["d_crop"]).max()) if len(e["d_crop"]) else 1.0
        for k, f in enumerate(order):
            ax = axes[r, k]; img = frames[int(c["sfi"][f])]; ax.imshow(img); ax.axis("off")
            ax.set_title(f"frame {int(c['sfi'][f])}", fontsize=8, pad=2)
            for j in np.where(c["cfpos"] == f)[0]:
                d = float(e["d_crop"][j]); b = c["cbox"][j].astype(float); col = RED if d > 0 else BLUE
                ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=col, lw=2.0))
                if abs(d) >= max(0.05, 0.25 * vmax):                                 # label only the influential objects
                    ax.text(b[0], max(b[1] - 3, 10), f"{d:+.2f}", color="white", fontsize=7, fontweight="bold", va="bottom",
                            bbox=dict(boxstyle="square,pad=0.12", fc=col, ec="none", alpha=0.95))
        verdict = "anomaly" if e["score"] > 0 else "normal"
        axes[r, 0].text(0, 1.20, f"({chr(97 + r)}) {kind}: clip {P['names'][i]}, truth {P['labels'][i]}, verdict {verdict} (score {e['score']:+.2f})",
                        transform=axes[r, 0].transAxes, fontsize=8.5, fontweight="bold", va="bottom")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0], [0], color=RED, lw=2.5), Line2D([0], [0], color=BLUE, lw=2.5)],
               ["pushes the score towards anomaly", "pushes the score towards normal"],
               loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.90, bottom=0.005, hspace=0.55, wspace=0.02)
    fig.savefig(path.replace(".png", ".pdf")); fig.savefig(path, dpi=300); plt.close(fig)
