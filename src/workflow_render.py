"""Render the visual analytics workflow (Fig. 1).

Top: the visual analytics process of Keim et al. (data, visualisation, models, knowledge) with its two self-loops
(user interaction on the visualisation, parameter refinement of the model) and the feedback loop back to the data.
Bottom: the process unrolled into the two iterations we actually ran. Every step card shows a thumbnail of the
figure that step produced, so the diagram doubles as a visual table of contents. It must be drawn after the other
figures exist (run_all.py calls it last).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

NAVY = "#17324D"
INK2 = "#4A5B69"
RED = "#C0392B"
KIND = {  # header colour, card fill
    "data": ("#3E5C76", "#EEF2F6"),
    "view": ("#1F7A6D", "#E8F4F1"),
    "model": ("#5B4B9A", "#EFEDF7"),
    "know": ("#B7791F", "#FDF4E3"),
}
W, H = 16.0, 13.2


def _thumb(fig, path: Path, x, y, w, h):
    """Place a picture so that it fits inside (x, y, w, h) in canvas units, keeping its aspect ratio."""
    if not path.exists():
        return
    img = plt.imread(path)
    ih, iw = img.shape[:2]
    r = min(w / iw, h / ih)
    tw, th = iw * r, ih * r
    ax = fig.add_axes([(x + (w - tw) / 2) / W, (y + (h - th) / 2) / H, tw / W, th / H])
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#C9D2DA")
        s.set_linewidth(0.8)


def render_workflow(output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    img = output.parent
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    ax.text(0.35, H - 0.3, "DAS732 A3 | Visual analytics workflow", fontsize=19, fontweight="bold", color=NAVY, va="top")
    ax.text(0.35, H - 0.78, "Top: the process of Keim et al. Bottom: the same process unrolled into the two iterations we ran; "
            "each card shows the figure that step produced.", fontsize=11.5, color=INK2, va="top")

    # ------------------------------------------------------------------ (1) the cycle
    ax.text(0.35, H - 1.35, "1   THE VISUAL ANALYTICS PROCESS", fontsize=12.5, fontweight="bold", color=NAVY, va="top")
    cy = H - 3.6
    nodes = {"data": (2.2, cy, "Data"), "view": (6.0, cy + 0.95, "Visualisation"), "model": (6.0, cy - 0.95, "Models"),
             "know": (9.8, cy, "Knowledge")}
    rad = 0.62
    for k, (x, y, lab) in nodes.items():
        ax.add_patch(Circle((x + 0.04, y - 0.05), rad, color="#00000012", zorder=1))
        ax.add_patch(Circle((x, y), rad, facecolor=KIND[k][0], edgecolor="white", lw=2.5, zorder=2))
        ax.text(x, y, lab, ha="center", va="center", fontsize=10.5 if len(lab) > 8 else 12, color="white", fontweight="bold", zorder=3)

    def link(a, b, both=False, color=INK2, lw=1.8, rad_=0.0, label=None, lx=0, ly=0):
        (x1, y1, _), (x2, y2, _) = nodes[a], nodes[b]
        d = np.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / d, (y2 - y1) / d
        ax.add_patch(FancyArrowPatch((x1 + ux * (rad + 0.05), y1 + uy * (rad + 0.05)), (x2 - ux * (rad + 0.08), y2 - uy * (rad + 0.08)),
                                     arrowstyle="<|-|>" if both else "-|>", mutation_scale=16, lw=lw, color=color,
                                     connectionstyle=f"arc3,rad={rad_}", zorder=1))
        if label:
            ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=9.5, color=INK2, ha="center", style="italic")
    link("data", "view", label="mapping", lx=-0.25, ly=0.28)
    link("data", "model", label="mining", lx=-0.25, ly=-0.45)
    link("view", "model", both=True, label="", lx=0)
    ax.text(6.18, cy, "interaction", fontsize=9.5, color=INK2, style="italic", va="center")
    link("view", "know", label="perception", lx=0.25, ly=0.28)
    link("model", "know", label="interpretation", lx=0.3, ly=-0.45)
    # the two self-loops of Keim's process
    for k, lab, dy in (("view", "user interaction", 1), ("model", "parameter refinement", -1)):
        x, y, _ = nodes[k]
        ax.add_patch(FancyArrowPatch((x - 0.35, y + dy * 0.55), (x + 0.35, y + dy * 0.55), arrowstyle="-|>", mutation_scale=12, lw=1.5,
                                     color=INK2, connectionstyle=f"arc3,rad={-1.4 * dy}", zorder=1))
        ax.text(x + 0.72, y + dy * 0.98, lab, fontsize=9.3, color=INK2, style="italic", va="center")
    # feedback loop knowledge -> data (below the cycle)
    xk, yk, _ = nodes["know"]
    xd, yd, _ = nodes["data"]
    ax.add_patch(FancyArrowPatch((xk, yk - rad - 0.05), (xd, yd - rad - 0.05), arrowstyle="-|>", mutation_scale=20, lw=3.0, color=RED,
                                 connectionstyle="arc3,rad=-0.55", zorder=1))
    ax.text((xk + xd) / 2, cy - 2.78, "Feedback loop", fontsize=12, fontweight="bold", color=RED, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=RED, lw=1.5))
    # legend / reading notes on the right
    lx, ly = 11.6, cy + 1.35
    ax.text(lx, ly, "How to read this figure", fontsize=11.5, fontweight="bold", color=NAVY, va="top")
    notes = [("data", "Data: the table the step works on"), ("view", "Visualisation: charts we look at"),
             ("model", "Models: K-means, logistic regression"), ("know", "Knowledge: what we infer")]
    for i, (k, txt) in enumerate(notes):
        ax.add_patch(FancyBboxPatch((lx, ly - 0.62 - i * 0.42), 0.26, 0.26, boxstyle="round,pad=0,rounding_size=0.05", fc=KIND[k][0], ec="none"))
        ax.text(lx + 0.4, ly - 0.49 - i * 0.42, txt, fontsize=10.2, color=NAVY, va="center")
    ax.plot([lx, lx + 0.26], [ly - 2.4, ly - 2.4], color=RED, lw=3)
    ax.text(lx + 0.4, ly - 2.4, "Feedback loop: an inference changes the data", fontsize=10.2, color=RED, va="center", fontweight="bold")
    ax.text(lx, ly - 2.85, "Self-loops: only the two in Keim's process\n(user interaction, parameter refinement).", fontsize=9.6, color=INK2, va="top")

    # ------------------------------------------------------------------ (2) unrolled
    ax.text(0.35, 6.45, "2   OUR PROJECT, UNROLLED", fontsize=12.5, fontweight="bold", color=NAVY, va="top")
    cw, ch, gap, x0 = 2.66, 2.2, 0.3, 0.85
    xs = [x0 + i * (cw + gap) for i in range(5)]
    y2 = 0.7
    y1 = y2 + ch + 0.95
    lanes = [
        [("data", "1  DATA", "Raw six-over state\n1,194 chases (Fig. 2)", "fig02_eligibility_sankey.png"),
         ("view", "2  VISUALISE", "Ridgelines, heatmap,\nworm plot (Figs. 3, 4, 14)", "fig04_i1_state_heatmap.png"),
         ("model", "3  MODEL", "K-means + logistic,\nraw columns (Fig. 5)", "fig05_i1_clusters.png"),
         ("view", "4  VISUALISE", "Score vs target\n(Fig. 6)", "fig06_i1_inference_target_vs_score.png"),
         ("know", "5  INFERENCE", "Same score,\ndifferent target\n→ the raw state misses\nwhat is still needed", None)],
        [("data", "6  DATA (changed)", "+ balls left, runs left,\nrequired run rate", None),
         ("view", "7  VISUALISE", "SPLOM, tipping point,\nwin maps (Figs. 7, 8, 15)", "fig08_i2_pressure_heatmap.png"),
         ("model", "8  MODEL", "K-means + logistic,\n+ required rate (Figs. 9–11)", "fig11_i2_probability_contours.png"),
         ("view", "9  VISUALISE", "ROC, eras, per-over,\nflow (Figs. 12, 13, 17–20)", "fig12_i2_roc_calibration.png"),
         ("know", "10  KNOWLEDGE", "AUC 0.729 → 0.890\nclusters 30–75% → 23–90%\ntipping point drifts\nwith the era", None)],
    ]
    for li, (row, yb) in enumerate(zip(lanes, (y1, y2))):
        ax.text(0.45, yb + ch / 2, ("ITERATION 1", "ITERATION 2")[li], rotation=90, ha="center", va="center", fontsize=12, fontweight="bold", color=INK2)
        for ci, (kind, title, sub, thumb) in enumerate(row):
            x = xs[ci]
            dark, fill = KIND[kind]
            ax.add_patch(FancyBboxPatch((x + 0.05, yb - 0.06), cw, ch, boxstyle="round,pad=0,rounding_size=0.12", fc="#00000010", ec="none"))
            ax.add_patch(FancyBboxPatch((x, yb), cw, ch, boxstyle="round,pad=0,rounding_size=0.12", fc=fill, ec=dark, lw=1.5))
            ax.add_patch(FancyBboxPatch((x, yb + ch - 0.42), cw, 0.42, boxstyle="round,pad=0,rounding_size=0.12", fc=dark, ec=dark, lw=1.5))
            ax.add_patch(Rectangle((x, yb + ch - 0.42), cw, 0.2, fc=dark, ec="none"))
            ax.text(x + 0.15, yb + ch - 0.21, title, fontsize=11, fontweight="bold", color="white", va="center")
            if thumb:
                _thumb(fig, img / thumb, x + 0.12, yb + 0.62, cw - 0.24, ch - 0.42 - 0.68)
                ax.text(x + cw / 2, yb + 0.33, sub, fontsize=9.2, color=NAVY, ha="center", va="center", linespacing=1.15)
            else:
                ax.text(x + cw / 2, yb + (ch - 0.42) / 2, sub, fontsize=10.6 if kind == "know" else 10.8, color=NAVY, ha="center",
                        va="center", linespacing=1.35, fontweight="bold" if kind == "know" else "normal")
            if ci < 4:
                ax.add_patch(FancyArrowPatch((x + cw + 0.03, yb + ch / 2), (xs[ci + 1] - 0.03, yb + ch / 2), arrowstyle="-|>",
                                             mutation_scale=16, lw=1.8, color=INK2))
    # feedback loop between the lanes
    kx, dx = xs[4] + cw / 2, xs[0] + cw / 2
    ymid = (y1 + y2 + ch) / 2
    ax.plot([kx, kx, dx], [y1, ymid, ymid], color=RED, lw=3.2, solid_capstyle="round", solid_joinstyle="round", zorder=5)
    ax.add_patch(FancyArrowPatch((dx, ymid), (dx, y2 + ch + 0.02), arrowstyle="-|>", mutation_scale=22, lw=3.2, color=RED, zorder=5))
    ax.text((kx + dx) / 2, ymid, "Feedback loop: the inference changes the dataset", fontsize=12, fontweight="bold", color=RED,
            ha="center", va="center", zorder=6, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=RED, lw=1.5))

    ax.text(0.35, 0.25, "Code: data_loading.py → preprocessing.py → visualization.py → modeling.py / analysis.py → transformation.py → "
            "visualization.py, over_by_over.py, unusual_views.py → run_all.py", fontsize=9.5, color=INK2, va="bottom")
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)
    return output
