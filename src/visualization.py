"""Report-ready visualizations for both iterations of the chase-state workflow.

Every figure uses a technique from the DAS732 course and has one job in the
visual analytics workflow (see the figure-rationale table in the report):

  fig02  Sankey diagram ............ data preparation (eligibility flow)
  fig03  Ridgeline plot ............ iteration 1, raw six-over runs by season
  fig04  Heatmap, diverging cmap ... iteration 1, raw state -> outcome
  fig05  Juxtaposed views .......... iteration 1, K-means on raw state
  fig06  Superimposed views + marginals + slope chart ... iteration-1 INFERENCE
  fig07  SPLOM ..................... iteration 2, transformed feature space
  fig08  Heatmap, diverging cmap ... iteration 2, required rate x wickets
  fig09  Parallel coordinates ...... iteration 2, K-means cluster profiles
  fig10  Parallel sets ............. iteration 1 cluster -> iteration 2 cluster -> outcome
  fig11  Filled contour map ........ iteration 2, logistic probability surface
  fig12  ROC + reliability diagram . model evaluation on the later-date holdout
  fig13  Small multiples ........... iteration 2, robustness across eras
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.collections
import matplotlib.ticker
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from src.analysis import RRR_LABELS, RUN_QUARTILES, TARGET_TERCILES, rrr_band


NAVY = "#17324D"
GREY = "#8A99A6"
LIGHT = "#E5E9EC"
# Okabe-Ito qualitative palette (colour-blind safe).
WON = "#0072B2"
LOST = "#D55E00"
CLUSTER = ["#009E73", "#56B4E9", "#E69F00", "#CC79A7"]
DIVERGING = "RdBu"  # success share centred on 50%
SEED = 732
ERA_TIPPING: dict[str, float] = {}  # filled by fig13: required rate at the 50 % point per era


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": NAVY,
        "text.color": NAVY,
        "xtick.color": "#4A5B69",
        "ytick.color": "#4A5B69",
        "axes.edgecolor": "#AAB7C1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
    })


def _save(fig: plt.Figure, folder: Path, name: str, outputs: list[Path]) -> None:
    path = folder / name
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)


def _jitter(values: pd.Series, width: float, rng: np.random.Generator) -> np.ndarray:
    return values.to_numpy(dtype=float) + rng.uniform(-width, width, len(values))


def _ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color, alpha=0.55):
    """Filled cubic-Bezier band from [y0a, y0b] at x0 to [y1a, y1b] at x1."""
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a),
             (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha))


def _heat(ax, values, counts, xlabels, ylabels, min_n=8):
    masked = np.ma.masked_where(~np.isfinite(values) | (counts < min_n), values)
    cmap = plt.get_cmap(DIVERGING).copy()
    cmap.set_bad(LIGHT)
    im = ax.imshow(masked, cmap=cmap, norm=TwoSlopeNorm(vmin=0, vcenter=0.5, vmax=1), aspect="auto")
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_yticks(range(len(ylabels)), ylabels)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            n = int(counts[i, j]) if np.isfinite(counts[i, j]) else 0
            if n >= min_n and np.isfinite(values[i, j]):
                v = values[i, j]
                ax.text(j, i, f"{v:.0%}\nn={n}", ha="center", va="center", fontsize=8.2,
                        color="white" if abs(v - 0.5) > 0.28 else NAVY, fontweight="bold")
            else:
                ax.text(j, i, f"n={n}\n(too few)" if n else "—", ha="center", va="center",
                        fontsize=7, color="#687985")
    for s in ax.spines.values():
        s.set_visible(False)
    return im


# ---------------------------------------------------------------------------
def make_figures(
    raw_states: pd.DataFrame,
    states: pd.DataFrame,
    audit: dict[str, object],
    initial_table: pd.DataFrame,
    inference_table: pd.DataFrame,
    clusters1: pd.DataFrame,
    centers1: pd.DataFrame,
    clusters2: pd.DataFrame,
    centers2: pd.DataFrame,
    model_results: dict[str, object],
    predictions: pd.DataFrame,
    era_table: pd.DataFrame,
    folder: Path,
) -> list[Path]:
    """Create the 12 analysis figures (the workflow diagram is drawn separately)."""
    folder.mkdir(parents=True, exist_ok=True)
    _style()
    rng = np.random.default_rng(SEED)
    out: list[Path] = []

    # ---------------- fig02: Sankey of the eligibility filter ----------------
    flow = audit["filter_flow"]
    total = int(audit["matches_input"])
    steps = [s for s in flow if s["removed"] > 0]
    fig, ax = plt.subplots(figsize=(11, 4.9))
    scale = 2.4 / total
    top = 4.0
    n_steps = len(steps)
    xs = np.linspace(0, 8.6, n_steps + 2)
    width_now = total * scale
    # Main band, narrowing as matches are removed from the bottom.
    for k, s in enumerate(steps):
        x0, x1 = xs[k], xs[k + 1]
        w0 = width_now
        w1 = s["remaining"] * scale
        _ribbon(ax, x0, top, top - w0, x1, top, top - w1 - s["removed"] * scale, "#5B8DB8", 0.85)
        # Branch peeling off downwards.
        y_branch_top = top - w1
        y_branch_bot = top - w0
        drop = 1.35 + 0.0 * k
        bx = x1 + 0.35
        if y_branch_top - y_branch_bot < 0.02:  # keep tiny exclusions visible
            y_branch_bot = y_branch_top - 0.02
        ax.text(x1, top + 0.06, f"{s['remaining']:,}", ha="center", va="bottom", fontsize=8.5, color=NAVY)
        _ribbon(ax, x1 - 0.001, y_branch_top, y_branch_bot, bx + 0.25,
                y_branch_top - drop, y_branch_bot - drop, "#C9573F", 0.7)
        ax.text(bx + 0.3, (y_branch_top + y_branch_bot) / 2 - drop - 0.05,
                f"{s['step']}\n−{s['removed']}", fontsize=7.6, color="#9C3F2C",
                ha="left", va="top")
        width_now = w1
    ax.add_patch(Rectangle((xs[n_steps], top - width_now), xs[-1] - xs[n_steps], width_now,
                           facecolor="#1F6F8B", edgecolor="none"))
    ax.text(xs[0] - 0.08, top - total * scale / 2, f"All matches\n{total:,}", ha="right",
            va="center", fontsize=10, fontweight="bold")
    ax.text(xs[-1] + 0.08, top - width_now / 2,
            f"Eligible chase states\n{int(audit['eligible_states']):,}\n"
            f"({int(audit['successful_chases'])} won / {int(audit['unsuccessful_chases'])} lost)",
            ha="left", va="center", fontsize=10, fontweight="bold", color="#1F6F8B")
    ax.set_xlim(-1.3, 11.2)
    ax.set_ylim(-0.4, 4.3)
    ax.axis("off")
    ax.set_title("Data preparation | Sankey diagram of the eligibility filter (match counts)", pad=6)
    _save(fig, folder, "fig02_eligibility_sankey.png", out)

    # ---------------- fig03: ridgeline of raw six-over runs by season --------
    rs = raw_states.copy()
    rs["year"] = pd.to_datetime(rs.match_date).dt.year
    years = sorted(rs.year.unique())
    medians = rs.groupby("year").runs_after_six.median()
    norm = plt.Normalize(medians.min(), medians.max())
    cmap = plt.get_cmap("viridis")
    grid = np.linspace(0, rs.runs_after_six.max() + 10, 400)
    fig, ax = plt.subplots(figsize=(8.6, 8.2))
    gap = 0.85
    for i, yr in enumerate(years):
        vals = rs.loc[rs.year.eq(yr), "runs_after_six"].to_numpy(dtype=float)
        dens = gaussian_kde(vals, bw_method=0.35)(grid)
        dens = dens / dens.max() * 1.55
        base = (len(years) - 1 - i) * gap
        color = cmap(norm(medians[yr]))
        ax.fill_between(grid, base, base + dens, color=color, alpha=0.9, lw=0, zorder=len(years) - i)
        ax.plot(grid, base + dens, color="white", lw=0.9, zorder=len(years) - i)
        ax.plot([medians[yr]] * 2, [base, base + 0.35], color=NAVY, lw=1.2, zorder=len(years) - i + 0.5)
        ax.text(-2, base + 0.12, f"{yr}  (n={len(vals)})", ha="right", va="bottom", fontsize=8)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-1, grid.max())
    ax.set_xlabel("Runs scored by the chasing side in overs 0–5 (raw iteration-1 field)")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, shrink=0.45, pad=0.02)
    cb.set_label("Season median (viridis, sequential)")
    ax.set_title("Iteration 1 | Ridgeline plot: the same powerplay score means different things by era", pad=10)
    _save(fig, folder, "fig03_i1_ridgeline_powerplay.png", out)

    # ---------------- fig04: diverging heatmap of raw state ------------------
    wickets = ["0", "1", "2", "3+"]
    rates = initial_table.pivot(index="wicket_band", columns="runs_quartile", values="success_rate").reindex(index=wickets, columns=RUN_QUARTILES)
    counts = initial_table.pivot(index="wicket_band", columns="runs_quartile", values="matches").reindex(index=wickets, columns=RUN_QUARTILES)
    fig, ax = plt.subplots(figsize=(8.0, 4.6), constrained_layout=True)
    im = _heat(ax, rates.to_numpy(float), counts.to_numpy(float), RUN_QUARTILES, wickets)
    ax.set_xlabel("Six-over runs, equal-frequency quartile (raw)")
    ax.set_ylabel("Wickets lost in overs 0–5")
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("Chase-success share (diverging, centre = 50%)")
    ax.set_title("Iteration 1 | Raw-state heatmap with a diverging colormap", pad=8)
    _save(fig, folder, "fig04_i1_state_heatmap.png", out)

    # ---------------- fig05: juxtaposed views of raw-state K-means ----------
    c1 = clusters1.merge(raw_states[["match_id", "runs_after_six", "wickets_lost_after_six"]], on="match_id")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [2.1, 1]},
                                  constrained_layout=True)
    for c, g in c1.groupby("cluster_iteration1"):
        ax.scatter(_jitter(g.runs_after_six, 0.35, rng), _jitter(g.wickets_lost_after_six, 0.22, rng),
                   s=10, alpha=0.5, color=CLUSTER[int(c) - 1], lw=0, label=f"C{int(c)}")
    ax.scatter(centers1.runs_after_six, centers1.wickets_lost_after_six, marker="X", s=140,
               color=NAVY, edgecolor="white", lw=1.2, zorder=5, label="centre")
    ax.set_xlabel("Six-over runs")
    ax.set_ylabel("Wickets lost (jittered)")
    ax.legend(ncol=5, fontsize=8, loc="upper right")
    ax.set_title("Iteration 1 | K-means (k=4) on raw state", pad=6)
    _cluster_dots(ax2, c1, "cluster_iteration1")
    ax2.set_title("Outcome per cluster", pad=6)
    _save(fig, folder, "fig05_i1_clusters.png", out)

    # ---------------- fig06: the iteration-1 INFERENCE -----------------------
    fig = plt.figure(figsize=(12.2, 5.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[4, 0.8, 0.55, 3.4], height_ratios=[0.8, 4],
                          wspace=0.06, hspace=0.05)
    ax = fig.add_subplot(gs[1, 0])
    axt = fig.add_subplot(gs[0, 0], sharex=ax)
    axr = fig.add_subplot(gs[1, 1], sharey=ax)
    axs = fig.add_subplot(gs[:, 3])
    for flag, color, lab in [(0, LOST, "Chase lost"), (1, WON, "Chase won")]:
        g = raw_states.loc[raw_states.chase_success.eq(flag)]
        ax.scatter(_jitter(g.runs_after_six, 0.4, rng), g.target_runs, s=9, alpha=0.45,
                   color=color, lw=0, label=f"{lab} (n={len(g)})")
        xr = np.linspace(raw_states.runs_after_six.min(), raw_states.runs_after_six.max(), 200)
        axt.fill_between(xr, gaussian_kde(g.runs_after_six)(xr), color=color, alpha=0.35, lw=0)
        yr = np.linspace(raw_states.target_runs.min(), raw_states.target_runs.max(), 200)
        axr.fill_betweenx(yr, gaussian_kde(g.target_runs)(yr), color=color, alpha=0.35, lw=0)
    # The highlighted band is the Q2 score range used in the text and in the slope chart.
    q2lo, q2hi = (raw_states.runs_after_six[pd.qcut(raw_states.runs_after_six, 4, labels=RUN_QUARTILES) == "Q2"]
                  .agg(["min", "max"]).astype(int))
    ax.axvspan(q2lo - 0.5, q2hi + 0.5, color="#F2C14E", alpha=0.25, lw=0)
    ax.text((q2lo + q2hi) / 2, raw_states.target_runs.max() + 2, f"same score (Q2)\n{q2lo}–{q2hi} runs", ha="center",
            va="bottom", fontsize=7.8, color="#8A6A12")
    ax.set_xlabel("Six-over runs (raw)")
    ax.set_ylabel("Target (first-innings total + 1)")
    ax.legend(loc="lower right", fontsize=8)
    axt.axis("off")
    axr.axis("off")
    axt.set_title("Superimposed views: score vs target, with marginal densities", pad=4, fontsize=11)
    # Slope chart: success by run quartile, one line per target tercile (raw only).
    tcol = {"Low target": "#1B7837", "Mid target": "#8C8C8C", "High target": "#B2182B"}
    for tt in TARGET_TERCILES:
        g = inference_table.loc[inference_table.target_tercile.eq(tt)].set_index("runs_quartile").reindex(RUN_QUARTILES)
        x = np.arange(len(RUN_QUARTILES))
        axs.fill_between(x, g.wilson_95_low, g.wilson_95_high, color=tcol[tt], alpha=0.13, lw=0)
        axs.plot(x, g.success_rate, "-o", color=tcol[tt], lw=2.2, ms=6, label=tt)
    q2 = inference_table.set_index(["runs_quartile", "target_tercile"])
    lo_v, hi_v = q2.loc[("Q2", "Low target"), "success_rate"], q2.loc[("Q2", "High target"), "success_rate"]
    axs.annotate("", xy=(1.08, hi_v), xytext=(1.08, lo_v),
                 arrowprops={"arrowstyle": "<->", "color": NAVY, "lw": 1.3})
    axs.text(1.15, (lo_v + hi_v) / 2, f"{(lo_v - hi_v) * 100:.0f} pp gap\nat the SAME\nscore quartile",
             fontsize=8.2, va="center")
    axs.set_xticks(range(len(RUN_QUARTILES)), [f"{q}\nruns" for q in RUN_QUARTILES])
    axs.set_ylim(0, 1.02)
    axs.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axs.set_ylabel("Chase-success share (95% Wilson band)")
    axs.legend(loc="upper left", fontsize=8.5)
    axs.grid(axis="y", color="#EEF1F3")
    axs.set_title("Same score, different target → different outcome", pad=8, fontsize=11)
    fig.suptitle("Iteration 1 | Inference: the raw state omits target context (raw fields only)",
                 x=0.06, ha="left", fontsize=12.5, fontweight="bold", y=1.0)
    _save(fig, folder, "fig06_i1_inference_target_vs_score.png", out)

    # ---------------- fig07: SPLOM of the transformed state ------------------
    cols = ["runs_after_six", "wickets_lost_after_six", "target_runs", "runs_remaining", "required_run_rate"]
    names = ["Six-over\nruns", "Wickets", "Target", "Runs\nremaining*", "Required\nrun rate*"]
    k = len(cols)
    fig, axes = plt.subplots(k, k, figsize=(10.5, 10.2))
    jit = {c: (_jitter(states[c], 0.25, rng) if c == "wickets_lost_after_six" else states[c].to_numpy(float)) for c in cols}
    won = states.chase_success.eq(1).to_numpy()
    for i in range(k):
        for j in range(k):
            a = axes[i, j]
            if i == j:
                xr = np.linspace(states[cols[i]].min(), states[cols[i]].max(), 200)
                for m, color in [(~won, LOST), (won, WON)]:
                    a.fill_between(xr, gaussian_kde(states.loc[m, cols[i]])(xr), color=color, alpha=0.4, lw=0)
                a.set_yticks([])
            elif i > j:
                a.scatter(jit[cols[j]][~won], jit[cols[i]][~won], s=3, alpha=0.35, color=LOST, lw=0)
                a.scatter(jit[cols[j]][won], jit[cols[i]][won], s=3, alpha=0.35, color=WON, lw=0)
            else:
                r = np.corrcoef(states[cols[i]], states[cols[j]])[0, 1]
                a.set_facecolor(plt.get_cmap("PuOr")((r + 1) / 2))
                a.patch.set_alpha(0.55)
                a.text(0.5, 0.5, f"r = {r:+.2f}", ha="center", va="center", fontsize=10,
                       transform=a.transAxes, fontweight="bold")
                a.set_xticks([]); a.set_yticks([])
            if i == k - 1:
                a.set_xlabel(names[j], fontsize=8.5)
            elif i != j or True:
                a.tick_params(labelbottom=False)
            if j == 0 and i != 0:
                a.set_ylabel(names[i], fontsize=8.5)
            elif j != 0:
                a.tick_params(labelleft=False)
            a.tick_params(labelsize=7)
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=WON, label="Chase won"),
                        plt.Line2D([], [], marker="o", ls="", color=LOST, label="Chase lost")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=10)
    fig.suptitle("Iteration 2 | SPLOM of the transformed state (* = feature added by the feedback loop)\n"
                 "lower: scatter by outcome · diagonal: density by outcome · upper: Pearson r",
                 x=0.04, ha="left", fontsize=12, fontweight="bold")
    fig.subplots_adjust(wspace=0.08, hspace=0.08, top=0.93, bottom=0.09)
    _save(fig, folder, "fig07_i2_splom.png", out)

    # ---------------- fig08: diverging heatmap RRR band x wickets -----------
    t = states.copy()
    t["rrr_band"] = rrr_band(t.required_run_rate)
    t["wicket_band"] = pd.cut(t.wickets_lost_after_six, [-1, 0, 1, 2, np.inf], labels=wickets)
    rates = t.pivot_table(index="wicket_band", columns="rrr_band", values="chase_success", aggfunc="mean", observed=False).reindex(index=wickets, columns=RRR_LABELS)
    counts = t.pivot_table(index="wicket_band", columns="rrr_band", values="chase_success", aggfunc="size", observed=False).reindex(index=wickets, columns=RRR_LABELS)
    fig, ax = plt.subplots(figsize=(10.2, 4.7), constrained_layout=True)
    im = _heat(ax, rates.to_numpy(float), counts.fillna(0).to_numpy(float), RRR_LABELS, wickets)
    ax.set_xlabel("Required run rate after six overs (runs per over) — transformed feature")
    ax.set_ylabel("Wickets lost in overs 0–5")
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("Chase-success share (diverging, centre = 50%)")
    ax.set_title("Iteration 2 | The tipping point: required rate × wickets (cells with n<8 greyed)", pad=8)
    _save(fig, folder, "fig08_i2_pressure_heatmap.png", out)

    # ---------------- fig09: parallel coordinates of iteration-2 clusters ---
    c2 = clusters2[["match_id", "cluster_iteration2"]].merge(states, on="match_id")
    pc_cols = ["runs_after_six", "wickets_lost_after_six", "target_runs", "runs_remaining", "required_run_rate", "chase_success"]
    pc_names = ["Six-over runs", "Wickets", "Target", "Runs remaining", "Required rate", "Outcome"]
    mins = c2[pc_cols].min()
    maxs = c2[pc_cols].max()
    normed = (c2[pc_cols] - mins) / (maxs - mins)
    normed["chase_success"] = normed["chase_success"] + rng.uniform(-0.06, 0.06, len(normed))
    fig, ax = plt.subplots(figsize=(11.5, 5.4), constrained_layout=True)
    xs_pc = np.arange(len(pc_cols))
    order = np.argsort(rng.random(len(c2)))
    for idx in order:
        cl = int(c2.cluster_iteration2.iloc[idx])
        ax.plot(xs_pc, normed.iloc[idx].to_numpy(), color=CLUSTER[cl - 1], alpha=0.07, lw=0.7)
    for cl, g in c2.groupby("cluster_iteration2"):
        med = ((g[pc_cols] - mins) / (maxs - mins)).median()
        med["chase_success"] = g.chase_success.mean()
        ax.plot(xs_pc, med.to_numpy(), color=CLUSTER[int(cl) - 1], lw=3.4,
                label=f"C{int(cl)} median · n={len(g)} · won {g.chase_success.mean():.0%}")
        ax.plot(xs_pc, med.to_numpy(), color="white", lw=0.8)
    for x, col in zip(xs_pc, pc_cols):
        ax.axvline(x, color="#9AA8B3", lw=1)
        lo, hi = mins[col], maxs[col]
        if col == "chase_success":
            ax.text(x + 0.04, 1.0, "won", fontsize=7.5, va="center"); ax.text(x + 0.04, 0.0, "lost", fontsize=7.5, va="center")
        else:
            fmt = "{:.1f}" if col == "required_run_rate" else "{:.0f}"
            ax.text(x + 0.04, 1.0, fmt.format(hi), fontsize=7.5, va="center")
            ax.text(x + 0.04, 0.0, fmt.format(lo), fontsize=7.5, va="center")
    ax.set_xticks(xs_pc, pc_names)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.1, 1.1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8.5)
    ax.set_title("Iteration 2 | Parallel coordinates of target-aware K-means clusters (bold = cluster median)", pad=8)
    _save(fig, folder, "fig09_i2_parallel_coordinates.png", out)

    # ---------------- fig10: parallel sets iter-1 cluster -> iter-2 -> outcome
    ps = clusters1[["match_id", "cluster_iteration1", "chase_success"]].merge(
        clusters2[["match_id", "cluster_iteration2"]], on="match_id")
    n_all = len(ps)
    gapf = 0.02
    def stacks(series, cats):
        cnt = series.value_counts().reindex(cats, fill_value=0)
        pos, y = {}, 1.0
        for c in cats:
            h = cnt[c] / n_all * (1 - gapf * (len(cats) - 1))
            pos[c] = [y, y - h]
            y -= h + gapf
        return pos
    cats1, cats2, cats3 = [1, 2, 3, 4], [1, 2, 3, 4], [1, 0]
    p1, p2, p3 = stacks(ps.cluster_iteration1, cats1), stacks(ps.cluster_iteration2, cats2), stacks(ps.chase_success, cats3)
    fig, ax = plt.subplots(figsize=(11, 6.0))
    X = [0, 1, 2]
    w = 0.05
    def draw_axis(x, pos, labels, colors):
        for c, (ya, yb) in pos.items():
            ax.add_patch(Rectangle((x - w / 2, yb), w, ya - yb, color=colors[c], zorder=3))
            ax.text(x + (w if x < 2 else w) * (-1.1 if x == 0 else 1.1), (ya + yb) / 2, labels[c],
                    ha="right" if x == 0 else "left", va="center", fontsize=8.5, fontweight="bold")
    def flows(src_col, dst_col, src_cats, dst_cats, psrc, pdst, x0, x1, color_of):
        cur_src = {c: psrc[c][0] for c in src_cats}
        cur_dst = {c: pdst[c][0] for c in dst_cats}
        for s in src_cats:
            for d in dst_cats:
                nflow = int(((ps[src_col] == s) & (ps[dst_col] == d)).sum())
                if not nflow:
                    continue
                h = nflow / n_all * (1 - gapf * 3)
                _ribbon(ax, x0 + w / 2, cur_src[s], cur_src[s] - h, x1 - w / 2, cur_dst[d], cur_dst[d] - h,
                        color_of(s, d), 0.45)
                cur_src[s] -= h
                cur_dst[d] -= h
    win1 = ps.groupby("cluster_iteration1").chase_success.mean()
    win2 = ps.groupby("cluster_iteration2").chase_success.mean()
    cnt1 = ps.cluster_iteration1.value_counts()
    cnt2 = ps.cluster_iteration2.value_counts()
    flows("cluster_iteration1", "cluster_iteration2", cats1, cats2, p1, p2, 0, 1, lambda s, d: CLUSTER[s - 1])
    flows("cluster_iteration2", "chase_success", cats2, cats3, p2, p3, 1, 2, lambda s, d: WON if d == 1 else LOST)
    draw_axis(0, p1, {c: f"I1-C{c}\nn={cnt1[c]} · won {win1[c]:.0%}" for c in cats1}, {c: CLUSTER[c - 1] for c in cats1})
    draw_axis(1, p2, {c: f"I2-C{c}\nwon {win2[c]:.0%}" for c in cats2}, {c: CLUSTER[c - 1] for c in cats2})
    draw_axis(2, p3, {1: f"Won\n{int(ps.chase_success.sum())}", 0: f"Lost\n{int((1 - ps.chase_success).sum())}"},
              {1: WON, 0: LOST})
    for x, lab in zip(X, ["Iteration-1 cluster\n(raw runs + wickets)", "Iteration-2 cluster\n(+ required rate)", "Outcome"]):
        ax.text(x, 1.06, lab, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xlim(-0.45, 2.45)
    ax.set_ylim(-0.04, 1.16)
    ax.axis("off")
    ax.set_title("Feedback effect | Parallel sets: how the transformation regroups the same 1,194 matches", pad=4)
    _save(fig, folder, "fig10_i2_parallel_sets.png", out)

    # ---------------- fig11: filled contour probability surface -------------
    m2 = model_results["models"]["iteration2_target_pressure"]
    feats = model_results["feature_sets"]["iteration2_target_pressure"]
    coef = m2["coefficients_standardized"]
    mean, sc = m2["feature_mean"], m2["feature_scale"]
    def prob(runs, wk, rrr):
        z = coef["intercept"]
        for f, v in zip(feats, (runs, wk, rrr)):
            z = z + coef[f] * (v - mean[f]) / sc[f]
        return 1 / (1 + np.exp(-z))
    rx = np.linspace(states.runs_after_six.min() - 2, states.runs_after_six.max() + 2, 200)
    ry = np.linspace(max(states.required_run_rate.min() - 0.5, 0), states.required_run_rate.max() + 0.5, 200)
    RX, RY = np.meshgrid(rx, ry)
    test = predictions.merge(states[["match_id", "runs_after_six", "wickets_lost_after_six", "required_run_rate"]], on="match_id")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True, constrained_layout=True)
    panels = [(1, test.wickets_lost_after_six.le(1), "1 wicket down (test: 0–1)"),
              (2, test.wickets_lost_after_six.eq(2), "2 wickets down (test: 2)"),
              (3, test.wickets_lost_after_six.ge(3), "3 wickets down (test: 3+)")]
    levels = np.linspace(0, 1, 11)
    for a, (wk, mask, title) in zip(axes, panels):
        Z = prob(RX, wk, RY)
        cf = a.contourf(RX, RY, Z, levels=levels, cmap=DIVERGING, norm=TwoSlopeNorm(0.5, 0, 1))
        cs = a.contour(RX, RY, Z, levels=[0.25, 0.5, 0.75], colors=[NAVY], linewidths=[0.7, 2.0, 0.7],
                       linestyles=["--", "-", "--"])
        a.clabel(cs, fmt=lambda v: f"{v:.0%}", fontsize=9.5)
        g = test.loc[mask]
        a.scatter(g.loc[g.chase_success.eq(1), "runs_after_six"], g.loc[g.chase_success.eq(1), "required_run_rate"],
                  marker="o", s=34, facecolor="white", edgecolor=NAVY, lw=1.0, label="test match: won")
        a.scatter(g.loc[g.chase_success.eq(0), "runs_after_six"], g.loc[g.chase_success.eq(0), "required_run_rate"],
                  marker="x", s=34, color="black", lw=1.3, label="test match: lost")
        a.set_title(title, fontsize=10.5)
        a.set_xlim(rx.min(), rx.max()); a.set_ylim(ry.min(), ry.max())
        a.set_xlabel("Six-over runs")
    axes[0].set_ylabel("Required run rate")
    axes[0].legend(loc="upper right", fontsize=9.5, framealpha=0.9, frameon=True)
    cb = fig.colorbar(cf, ax=axes, shrink=0.9, pad=0.01)
    cb.set_label("Predicted P(chase won)")
    fig.suptitle("Iteration 2 | Filled contour map of the target-aware logistic model (bold line = 50% decision boundary)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    _save(fig, folder, "fig11_i2_probability_contours.png", out)

    # ---------------- fig12: ROC + reliability diagram ----------------------
    y = predictions.chase_success.to_numpy(int)
    series = [("baseline_probability", "Majority baseline", GREY, "majority_baseline_probability"),
              ("iteration1_raw_state_probability", "Iteration 1: raw state", CLUSTER[2], "iteration1_raw_state"),
              ("iteration2_target_pressure_probability", "Iteration 2: + required rate", WON, "iteration2_target_pressure")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 5.0), constrained_layout=True)
    for col, lab, color, key in series:
        p = predictions[col].to_numpy(float)
        thr = np.r_[np.inf, np.unique(p)[::-1]]
        tpr = [((p >= t) & (y == 1)).sum() / max((y == 1).sum(), 1) for t in thr]
        fpr = [((p >= t) & (y == 0)).sum() / max((y == 0).sum(), 1) for t in thr]
        m = model_results["models"][key]
        a1.plot(fpr, tpr, color=color, lw=2.2, label=f"{lab}  AUC={m['roc_auc']:.3f}")
        if key != "majority_baseline_probability":
            bins = np.linspace(0, 1, 6)
            idx = np.clip(np.digitize(p, bins) - 1, 0, 4)
            mp = [p[idx == b].mean() for b in range(5) if (idx == b).any()]
            mo = [y[idx == b].mean() for b in range(5) if (idx == b).any()]
            nn = [(idx == b).sum() for b in range(5) if (idx == b).any()]
            a2.plot(mp, mo, "-", color=color, lw=1.8)
            a2.scatter(mp, mo, s=np.array(nn) * 2.2, color=color, alpha=0.8, edgecolor="white",
                       label=f"{lab}  Brier={m['brier_score']:.3f}")
    a1.plot([0, 1], [0, 1], ls=":", color=GREY)
    a1.set_xlabel("False-positive rate"); a1.set_ylabel("True-positive rate")
    a1.legend(loc="lower right", fontsize=8.5)
    a1.set_title("ROC curves on the later-date holdout", fontsize=11)
    a2.plot([0, 1], [0, 1], ls=":", color=GREY, label="perfect calibration")
    a2.set_xlim(0, 1); a2.set_ylim(0, 1)
    a2.set_xlabel("Mean predicted P(won) in bin"); a2.set_ylabel("Observed share won")
    a2.legend(loc="upper left", fontsize=8.5)
    a2.set_title("Reliability diagram (bubble area = matches in bin)", fontsize=11)
    sp = model_results["split"]
    fig.suptitle(f"Model evaluation | {sp['test_rows']} test matches from {sp['test_date_min']} onward "
                 f"(trained on {sp['train_rows']} earlier matches)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    _save(fig, folder, "fig12_i2_roc_calibration.png", out)

    # ---------------- fig13: small multiples across eras --------------------
    eras = list(dict.fromkeys(era_table.era))
    fig, axes = plt.subplots(1, len(eras), figsize=(13, 4.3), sharey=True, constrained_layout=True)
    for a, era in zip(axes, eras):
        g = era_table.loc[era_table.era.eq(era)].set_index("rrr_band").reindex(RRR_LABELS)
        ok = g.matches.ge(8)
        x = np.arange(len(RRR_LABELS))
        a.fill_between(x[ok], g.wilson_95_low[ok], g.wilson_95_high[ok], color=WON, alpha=0.15, lw=0)
        a.plot(x[ok], g.success_rate[ok], "-o", color=WON, ms=4.5, lw=2)
        a.axhline(0.5, color=GREY, lw=0.8, ls=":")
        # 50 % point: where the curve crosses 50 % (linear interpolation between band midpoints).
        xs, ys = x[ok.to_numpy()], g.success_rate[ok].to_numpy(float)
        mids = [6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5]
        for i in range(len(ys) - 1):
            if ys[i] >= 0.5 > ys[i + 1]:
                xc = xs[i] + (ys[i] - 0.5) / (ys[i] - ys[i + 1]) * (xs[i + 1] - xs[i])
                rate = mids[int(xs[i])] + (xc - xs[i])
                ERA_TIPPING[era] = float(rate)
                a.scatter(xc, 0.5, marker="D", s=60, color=NAVY, zorder=5)
                a.text(xc + 0.15, 0.53, f"50% at {rate:.1f}", fontsize=9, color=NAVY, fontweight="bold")
                break
        a.set_xticks(x, RRR_LABELS, rotation=45, fontsize=7.5)
        a.set_title(f"{era}\nmedian six-over runs {g.era_median_runs_after_six.iloc[0]:.0f} · "
                    f"target {g.era_median_target.iloc[0]:.0f}", fontsize=9.5)
        a.set_xlabel("Required run rate")
        a.grid(axis="y", color="#EEF1F3")
    axes[0].set_ylabel("Chase-success share (95% Wilson band)")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle("Iteration 2 | Small multiples by era: the curve keeps its shape, but its 50% point moves with the era (diamonds)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    _save(fig, folder, "fig13_i2_era_small_multiples.png", out)

    return out


def _cluster_dots(ax, frame: pd.DataFrame, label: str) -> None:
    """Dot-and-interval plot of chase-success share per cluster."""
    from src.analysis import cluster_outcomes
    co = cluster_outcomes(frame, label)
    for _, r in co.iterrows():
        c = int(r.cluster)
        ax.plot([r.wilson_95_low, r.wilson_95_high], [c, c], color=CLUSTER[c - 1], lw=3, alpha=0.6)
        ax.scatter(r.success_rate, c, s=70, color=CLUSTER[c - 1], edgecolor="white", zorder=3)
        ax.text(r.wilson_95_high + 0.03, c, f"{r.success_rate:.0%} (n={int(r.matches)})", va="center", fontsize=8)
    ax.axvline(0.5, color=GREY, ls=":", lw=0.9)
    ax.set_xlim(0, 1.25)
    ax.set_ylim(4.6, 0.4)
    ax.set_yticks([1, 2, 3, 4], [f"C{i}" for i in range(1, 5)])
    ax.set_xlabel("Chase-success share (95% Wilson)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


# ---------------------------------------------------------------------------
# Three extra views (Figs. 14-16), drawn in the same style as Figs. 2-13.
def _panel(ax, letter: str, title: str) -> None:
    """A2-style panel label: bold letter, then a short title."""
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=11, fontweight="bold", color=NAVY, pad=8)


def make_extra_figures(states: pd.DataFrame, model_results: dict[str, object], deliveries: pd.DataFrame,
                       folder: Path) -> tuple[list[Path], dict[str, object]]:
    _style()
    out: list[Path] = []
    stats: dict[str, object] = {"era_tipping_rrr": dict(ERA_TIPPING)}

    # ---------------- fig14: worm plot of every chase ----------------------
    d = deliveries[(deliveries.super_over.fillna(0) == 0) & (deliveries.innings == 2) & deliveries.match_id.isin(states.match_id)]
    po = d.groupby(["match_id", "over"], as_index=False).total_runs.sum().sort_values(["match_id", "over"])
    po["cum"] = po.groupby("match_id").total_runs.cumsum()
    po = po.merge(states[["match_id", "target_runs", "chase_success", "match_date"]], on="match_id")
    po["needed"] = (po.target_runs - po["cum"]).clip(lower=0)
    po["k"] = po.over + 1
    po["year"] = pd.to_datetime(po.match_date).dt.year
    med6 = po[po.k == 6].groupby("chase_success").needed.median()
    stats["worm_needed_at_six"] = {"won": float(med6[1]), "lost": float(med6[0])}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True, constrained_layout=True)
    for a, letter, (title, mask) in zip(axes, "AB", (("2008–2022", po.year < 2023), ("2023–2026 (Impact Player era)", po.year >= 2023))):
        g = po[mask]
        for flag, color, lab in ((0, LOST, "lost"), (1, WON, "won")):
            sub = g[g.chase_success == flag]
            segs = [np.column_stack([np.r_[0, m.k], np.r_[m.target_runs.iloc[0], m.needed]]) for _, m in sub.groupby("match_id")]
            a.add_collection(matplotlib.collections.LineCollection(segs, colors=color, alpha=0.12, linewidths=0.6))
            live = sub.groupby("k").match_id.nunique()
            med = sub.groupby("k").needed.median()[live >= 15]
            a.plot(med.index, med.values, color=color, lw=2.8, label=f"chase {lab} (median)")
        a.axvline(6, color=NAVY, lw=1, ls="--")
        a.text(6.2, 262, "six-over\ncheckpoint", fontsize=8.5, va="top", color=NAVY)
        a.set_xlim(0, 20)
        a.set_ylim(0, 270)
        a.set_xticks(range(0, 21, 2))
        a.set_xlabel("Overs completed in the chase")
        a.grid(axis="y", color="#EEF1F3")
        _panel(a, letter, title)
    axes[0].set_ylabel("Runs still needed")
    axes[1].legend(loc="upper right", fontsize=9)
    fig.suptitle(f"Iteration 1 | Worm plot of every chase: after six overs, won chases still need {med6[1]:.0f} runs (median), lost chases {med6[0]:.0f}",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    _save(fig, folder, "fig14_i1_chase_worms.png", out)

    # ---------------- fig15: win-chance maps for three targets -------------
    m2 = model_results["models"]["iteration2_target_pressure"]
    feats = model_results["feature_sets"]["iteration2_target_pressure"]
    coef, mean, sc = m2["coefficients_standardized"], m2["feature_mean"], m2["feature_scale"]

    def prob(runs, wk, rrr):
        z = coef["intercept"]
        for f, v in zip(feats, (runs, wk, rrr)):
            z = z + coef[f] * (v - mean[f]) / sc[f]
        return 1 / (1 + np.exp(-z))
    runs = np.linspace(10, 100, 181)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9), sharey=True, constrained_layout=True)
    maps = {}
    im = None
    for a, letter, tgt in zip(axes, "ABC", (140, 170, 200)):
        W = np.arange(0, 6)
        P = np.array([[prob(r, w, (tgt - r) * 6 / 84) for r in runs] for w in W])
        im = a.imshow(P, extent=[runs[0], runs[-1], 5.5, -0.5], aspect="auto", cmap=DIVERGING, norm=TwoSlopeNorm(0.5, 0, 1))
        RR, WW = np.meshgrid(runs, np.linspace(-0.5, 5.5, 121))
        a.contour(RR, WW, prob(RR, np.clip(np.round(WW), 0, 5), (tgt - RR) * 6 / 84), levels=[0.25, 0.5, 0.75],
                  colors=[NAVY], linewidths=[0.8, 2.2, 0.8])
        near = states[(states.target_runs - tgt).abs() <= 12]
        rng = np.random.default_rng(tgt)
        for flag, color in ((0, LOST), (1, WON)):
            m = near[near.chase_success == flag]
            a.scatter(m.runs_after_six, m.wickets_lost_after_six + rng.uniform(-.15, .15, len(m)), s=16, color=color, edgecolor="white", lw=0.5)
        maps[str(tgt)] = {"50_for_1": float(prob(50, 1, (tgt - 50) * 6 / 84)), "50_for_3": float(prob(50, 3, (tgt - 50) * 6 / 84))}
        a.set_yticks(range(6))
        a.set_xlabel("Runs after six overs")
        _panel(a, letter, f"Target {tgt}: 50 for 1 gives a {maps[str(tgt)]['50_for_1']:.0%} chance")
    axes[0].set_ylabel("Wickets lost after six overs")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.01)
    cb.set_label("Model's chance that the chase is won")
    stats["win_chance_maps"] = maps
    fig.suptitle("Iteration 2 | Win-chance maps: the same six-over score is worth very different amounts against different targets",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    _save(fig, folder, "fig15_i2_win_chance_maps.png", out)

    # ---------------- fig16: what each model looks at ----------------------
    nice = {"runs_after_six": "Six-over runs", "wickets_lost_after_six": "Wickets lost", "required_run_rate": "Required run rate"}
    order = ["runs_after_six", "wickets_lost_after_six", "required_run_rate"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharex=True, constrained_layout=True)
    for a, letter, (key, title) in zip(axes, "AB", (("iteration1_raw_state", "Iteration 1 model (raw state)"),
                                                     ("iteration2_target_pressure", "Iteration 2 model (+ required rate)"))):
        c = model_results["models"][key]["coefficients_standardized"]
        y = np.arange(len(order))[::-1]
        for yy, f in zip(y, order):
            if f in c:
                v = c[f]
                a.barh(yy, v, color=WON if v > 0 else LOST, height=0.55)
                a.text(v + (0.03 if v > 0 else -0.03), yy, f"{v:+.2f}", va="center", ha="left" if v > 0 else "right",
                       fontsize=10.5, fontweight="bold", color=NAVY)
            else:
                a.text(-1.4, yy, "(not used in this model)", va="center", fontsize=9, color=GREY, style="italic")
        a.axvline(0, color=NAVY, lw=1)
        a.set_yticks(y, [nice[f] for f in order])
        a.set_xlim(-1.45, 0.55)
        a.set_xlabel("Weight (change in log-odds of winning per 1 standard deviation)")
        a.grid(axis="x", color="#EEF1F3")
        _panel(a, letter, title)
    fig.suptitle("Models | What each logistic regression looks at: after the feedback loop the required run rate matters most",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    _save(fig, folder, "fig16_models_weights.png", out)
    return out, stats
