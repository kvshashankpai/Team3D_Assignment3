"""An unusual view of the whole chase (Fig. 20), built from the over-by-over states.

* Fig. 20  flow field      - vector field (as in our A2 quiver/streamline task): where chases drift from each state.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from src.over_by_over import checkpoints
from src.visualization import DIVERGING, GREY, LOST, NAVY, WON, _panel, _save, _style


def make_unusual_figures(deliveries: pd.DataFrame, states: pd.DataFrame, folder: Path):
    _style()
    out: list[Path] = []
    stats: dict[str, object] = {}
    cp = checkpoints(deliveries, states)
    cp["year"] = pd.to_datetime(cp.match_date).dt.year

    # ---------------- fig20: flow field of the chase ----------------------
    nxt = cp[["match_id", "k", "rrr"]].copy()
    nxt["k"] = nxt.k - 1
    pairs = cp.merge(nxt.rename(columns={"rrr": "rrr_next"}), on=["match_id", "k"], how="left")
    ks = np.arange(1, 19)
    rbins = np.arange(4, 17, 1.0)
    U = np.full((len(rbins) - 1, len(ks)), np.nan)
    V = np.full_like(U, np.nan)
    W = np.full_like(U, np.nan)
    N = np.zeros_like(U)
    for j, k in enumerate(ks):
        g = pairs[pairs.k == k]
        b = pd.cut(g.rrr, rbins, labels=False)
        for i in range(len(rbins) - 1):
            c = g[b == i]
            if len(c) >= 8:
                done = c.rrr_next.isna()            # chase ended in the next over
                cont = c[~done]
                if len(cont) >= 5:
                    V[i, j] = (cont.rrr_next - cont.rrr).mean()
                    U[i, j] = 1.0
                W[i, j] = c.chase_success.mean()
                N[i, j] = len(c)
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.55, 1]})
    a = axes[0]
    yc = (rbins[:-1] + rbins[1:]) / 2
    im = a.imshow(np.ma.masked_invalid(W), origin="lower", aspect="auto", cmap=DIVERGING, norm=TwoSlopeNorm(0.5, 0, 1),
                  extent=[ks[0] - 0.5, ks[-1] + 0.5, rbins[0], rbins[-1]])
    KK, RR = np.meshgrid(ks, yc)
    scale_v = np.nan_to_num(V)
    a.quiver(KK, RR, np.where(np.isnan(U), 0, U) * 0.8, scale_v, angles="xy", scale_units="xy", scale=1, width=0.004,
             color=NAVY, alpha=np.where(np.isnan(U), 0, 0.9).ravel())
    # where does the average drift turn from "getting easier" to "getting harder"?
    zero = []
    for j, k in enumerate(ks):
        col = V[:, j]
        for i in range(len(col) - 1):
            if np.isfinite(col[i]) and np.isfinite(col[i + 1]) and col[i] <= 0 < col[i + 1]:
                zero.append((k, yc[i] + (0 - col[i]) / (col[i + 1] - col[i]) * (yc[i + 1] - yc[i])))
                break
    if zero:
        zk, zr = zip(*zero)
        zr = pd.Series(zr).rolling(3, center=True, min_periods=1).median().to_numpy()
        zero = list(zip(zk, zr))
        a.plot(zk, zr, color="#F2C14E", lw=3.2, solid_capstyle="round")
        a.text(zk[-1] + 0.2, zr[-1], "point of\nno return", color="#7A5C0E", fontsize=9.5, fontweight="bold", va="center")
        stats["no_return_rrr"] = {int(k): float(r) for k, r in zero}
    a.set_xlabel("Overs completed")
    a.set_ylabel("Required run rate (runs per over)")
    _panel(a, "A", "Average move over the next over (arrows) on top of the share of chases won (colour)")
    cb = fig.colorbar(im, ax=a, shrink=0.85, pad=0.01)
    cb.set_label("Share of chases won from this state")
    b = axes[1]
    for k, col in ((6, "#4C8C2B"), (12, "#7B3294"), (16, NAVY)):
        g = pairs[(pairs.k == k) & pairs.rrr_next.notna()]
        bb = pd.cut(g.rrr, rbins)
        mv = g.groupby(bb, observed=True).apply(lambda d: (d.rrr_next - d.rrr).mean() if len(d) >= 8 else np.nan)
        b.plot([iv.mid for iv in mv.index], mv.values, "-o", color=col, lw=2.2, ms=5, label=f"after over {k}")
    b.axhline(0, color=GREY, lw=1)
    b.text(15.8, 0.08, "above 0: the chase gets harder", fontsize=8.5, color=LOST, va="bottom", ha="right")
    b.text(15.8, -0.08, "below 0: the chase gets easier", fontsize=8.5, color=WON, va="top", ha="right")
    b.set_xlabel("Required run rate now")
    b.set_ylabel("Average change in required rate next over")
    b.legend(fontsize=9, loc="upper left")
    b.grid(color="#EEF1F3")
    _panel(b, "B", "The drift, read off at three moments")
    nr = list(stats.get("no_return_rrr", {}).items())
    sub = f" around {nr[0][1]:.1f} an over early on and about {nr[-1][1]:.1f} late" if nr else ""
    fig.suptitle(f"Flow field | Above the yellow line chases tend to get harder each over, below it easier: the 'point of no return'{sub}",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    _save(fig, folder, "fig20_chase_flow_field.png", out)

    return out, stats
