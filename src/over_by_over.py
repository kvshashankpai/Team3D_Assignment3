"""Over-by-over view of the chase: states after every over, per-over models, and three figures (Figs. 17-19).

Same rules as the six-over analysis: the same 1,194 eligible chases, the same time split (train before the cut-off
date, test on later matches), logistic regression only. A chase state after over k is kept while the chase is
still open: 6k legal balls bowled, target not yet reached and fewer than 10 wickets down.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from src.analysis import RRR_LABELS, rrr_band
from src.visualization import CLUSTER, DIVERGING, GREY, LOST, NAVY, WON, _panel, _save, _style

TEAM_SHORT = {"Chennai Super Kings": "CSK", "Mumbai Indians": "MI", "Royal Challengers Bengaluru": "RCB",
              "Royal Challengers Bangalore": "RCB", "Kolkata Knight Riders": "KKR", "Rajasthan Royals": "RR",
              "Delhi Capitals": "DC", "Delhi Daredevils": "DC", "Punjab Kings": "PBKS", "Kings XI Punjab": "PBKS",
              "Sunrisers Hyderabad": "SRH", "Gujarat Titans": "GT", "Lucknow Super Giants": "LSG", "Gujarat Lions": "GL",
              "Rising Pune Supergiant": "RPS", "Rising Pune Supergiants": "RPS", "Deccan Chargers": "DCH",
              "Pune Warriors": "PWI", "Kochi Tuskers Kerala": "KTK"}


def checkpoints(deliveries: pd.DataFrame, states: pd.DataFrame) -> pd.DataFrame:
    d = deliveries[(deliveries.super_over.fillna(0) == 0) & (deliveries.innings == 2) & deliveries.match_id.isin(states.match_id)].copy()
    d["legal"] = (d.wides.fillna(0).eq(0) & d.noballs.fillna(0).eq(0)).astype(int)
    po = d.groupby(["match_id", "over"], as_index=False).agg(r=("total_runs", "sum"), w=("wicket", "sum"), l=("legal", "sum"))
    po = po.sort_values(["match_id", "over"])
    po["runs"] = po.groupby("match_id").r.cumsum()
    po["wickets"] = po.groupby("match_id").w.cumsum()
    po["legal_cum"] = po.groupby("match_id").l.cumsum()
    po["k"] = po.over + 1
    po["w_in_over"] = po.w
    cp = po[po.k.between(1, 19) & po.legal_cum.eq(6 * po.k)].merge(
        states[["match_id", "match_date", "target_runs", "chase_success", "batting_team", "winner"]], on="match_id")
    cp["balls_left"] = 120 - 6 * cp.k
    cp["runs_left"] = cp.target_runs - cp.runs
    cp = cp[(cp.runs_left > 0) & (cp.wickets < 10)].copy()
    cp["rrr"] = cp.runs_left * 6 / cp.balls_left
    return cp[["match_id", "match_date", "k", "runs", "wickets", "w_in_over", "balls_left", "runs_left", "rrr", "target_runs",
               "chase_success", "batting_team", "winner"]]


def _auc(y, p):
    from scipy.stats import rankdata
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def per_over_models(cp: pd.DataFrame, cutoff: str):
    """One logistic model per over, raw (runs, wickets) and target-aware (required rate, wickets)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cut = pd.Timestamp(cutoff)
    cp = cp.copy()
    cp["p_raw"], cp["p_aware"] = np.nan, np.nan
    rows = []
    for k, g in cp.groupby("k"):
        tr, te = g[g.match_date < cut], g[g.match_date >= cut]
        if te.chase_success.nunique() < 2 or len(te) < 30:
            continue
        row = {"k": int(k), "n_test": int(len(te))}
        for name, cols in (("raw", ["runs", "wickets"]), ("aware", ["rrr", "wickets"])):
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(tr[cols], tr.chase_success)
            p = m.predict_proba(te[cols])[:, 1]
            cp.loc[te.index, f"p_{name}"] = p
            row[f"auc_{name}"] = float(_auc(te.chase_success.to_numpy(), p))
        rows.append(row)
    return cp, pd.DataFrame(rows)


def make_over_figures(deliveries, states, model_results, folder: Path):
    _style()
    out: list[Path] = []
    cutoff = model_results["split"]["cutoff_date_inclusive_for_test"]
    cp = checkpoints(deliveries, states)
    cp, sw = per_over_models(cp, cutoff)
    stats = {}

    # ---------------- fig17: when is a chase decided? ----------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [1.5, 1]})
    a = axes[0]
    a.plot(sw.k, sw.auc_raw, "-o", color=CLUSTER[2], lw=2.4, ms=5, label="raw state: runs, wickets")
    a.plot(sw.k, sw.auc_aware, "-o", color=WON, lw=2.4, ms=5, label="target-aware: required rate, wickets")
    a.fill_between(sw.k, sw.auc_raw, sw.auc_aware, color=WON, alpha=0.08)
    a.axvline(6, color=NAVY, lw=1, ls="--")
    a.text(6.2, 0.56, "six-over checkpoint\n(our main analysis)", fontsize=8.5, color=NAVY)
    for k in (1, 6, 12, 18):
        r = sw.set_index("k").loc[k]
        a.annotate(f"{r.auc_aware:.2f}", (k, r.auc_aware), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=WON, fontweight="bold")
        a.annotate(f"{r.auc_raw:.2f}", (k, r.auc_raw), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=9, color="#B07A00", fontweight="bold")
    a.set_ylim(0.5, 1.0)
    a.set_xticks(range(1, 20, 2))
    a.set_xlabel("Overs completed in the chase")
    a.set_ylabel("ROC-AUC on later test matches")
    a.legend(loc="lower right", fontsize=9)
    a.grid(axis="y", color="#EEF1F3")
    _panel(a, "A", "How well each state predicts the result, over by over")
    b = axes[1]
    b.bar(sw.k, sw.n_test, color="#9DB4C4")
    b.set_xticks(range(1, 20, 2))
    b.set_xlabel("Overs completed in the chase")
    b.set_ylabel("Open chases in the test set")
    b.grid(axis="y", color="#EEF1F3")
    _panel(b, "B", "How many test chases are still open")
    s = sw.set_index("k")
    stats["auc_by_over"] = {int(k): {"raw": float(r.auc_raw), "aware": float(r.auc_aware), "n": int(r.n_test)} for k, r in s.iterrows()}
    fig.suptitle(f"Iteration 2 | When is a chase decided? Knowing the target helps at every over (after over 1: AUC {s.loc[1, 'auc_raw']:.2f} vs {s.loc[1, 'auc_aware']:.2f})",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    _save(fig, folder, "fig17_i2_decided_by_over.png", out)

    # ---------------- fig18: win-chance journeys of six test matches -------
    te = cp[cp.p_aware.notna()]
    summ = []
    for mid, g in te.groupby("match_id"):
        if g.k.max() < 15:
            continue
        summ.append({"match_id": mid, "won": int(g.chase_success.iloc[0]), "lo": g.p_aware.min(), "hi": g.p_aware.max()})
    summ = pd.DataFrame(summ)
    picks = list(summ[summ.won == 1].nsmallest(3, "lo").match_id) + list(summ[summ.won == 0].nlargest(3, "hi").match_id)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.6), sharex=True, sharey=True, constrained_layout=True)
    journeys = []
    for i, (a, mid) in enumerate(zip(axes.ravel(), picks)):
        g = te[te.match_id == mid].sort_values("k")
        won = int(g.chase_success.iloc[0])
        col = WON if won else LOST
        a.axhline(0.5, color=GREY, lw=0.8, ls=":")
        a.fill_between(g.k, 0.5, g.p_aware, color=col, alpha=0.15)
        a.plot(g.k, g.p_aware, color=col, lw=2.6, label="target-aware model")
        a.plot(g.k, g.p_raw, color="#7A7A7A", lw=1.2, ls="--", label="raw-state model")
        wk = g[g.w_in_over > 0]
        a.scatter(wk.k, wk.p_aware, marker="v", s=46, color=NAVY, zorder=5, label="wicket in that over")
        team = TEAM_SHORT.get(g.batting_team.iloc[0], g.batting_team.iloc[0])
        date = pd.Timestamp(g.match_date.iloc[0])
        title = f"{team} chasing {int(g.target_runs.iloc[0])}, {date:%b %Y}: {'won' if won else 'lost'}"
        _panel(a, "ABCDEF"[i], title)
        a.set_ylim(-0.02, 1.02)
        a.set_xlim(1, 19.5)
        a.set_xticks([1, 5, 10, 15, 19])
        a.grid(axis="y", color="#EEF1F3")
        journeys.append({"team": team, "target": int(g.target_runs.iloc[0]), "date": f"{date:%b %Y}", "won": won,
                         "low": float(g.p_aware.min()), "high": float(g.p_aware.max())})
    for a in axes[1]:
        a.set_xlabel("Overs completed")
    for a in axes[:, 0]:
        a.set_ylabel("Chance of winning")
    axes[0, 0].legend(loc="upper right", fontsize=8.3)
    stats["journeys"] = journeys
    fig.suptitle("Iteration 2 | Win-chance journeys of six test matches: three comebacks (top) and three collapses (bottom)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    _save(fig, folder, "fig18_i2_win_chance_journeys.png", out)

    # ---------------- fig19: season x required-rate heatmap ----------------
    st = states.copy()
    st["year"] = pd.to_datetime(st.match_date).dt.year
    st["band"] = rrr_band(st.required_run_rate)
    rates = st.pivot_table(index="year", columns="band", values="chase_success", aggfunc="mean", observed=False).reindex(columns=RRR_LABELS)
    counts = st.pivot_table(index="year", columns="band", values="chase_success", aggfunc="size", observed=False).reindex(columns=RRR_LABELS).fillna(0)
    share_hi = st.groupby("year").required_run_rate.apply(lambda v: (v >= 10).mean())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7.0), constrained_layout=True, gridspec_kw={"width_ratios": [3, 1]}, sharey=True)
    a = axes[0]
    vals = np.ma.masked_where(counts.to_numpy() < 4, rates.to_numpy(float))
    cmap = plt.get_cmap(DIVERGING).copy()
    cmap.set_bad("#E5E9EC")
    im = a.imshow(vals, cmap=cmap, norm=TwoSlopeNorm(0.5, 0, 1), aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            n = int(counts.iloc[i, j])
            if n >= 4:
                v = rates.iloc[i, j]
                a.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8.2, color="white" if abs(v - 0.5) > 0.3 else NAVY, fontweight="bold")
            elif n:
                a.text(j, i, f"n={n}", ha="center", va="center", fontsize=7, color="#687985")
    a.set_xticks(range(len(RRR_LABELS)), RRR_LABELS)
    a.set_yticks(range(len(rates.index)), [str(y) for y in rates.index])
    a.set_xlabel("Required run rate after six overs (runs per over)")
    a.set_ylabel("Season")
    a.axhline(list(rates.index).index(2023) - 0.5, color=NAVY, lw=1.6, ls="--")
    _panel(a, "A", "Share of chases won by season and required-rate band (grey: fewer than 4 chases)")
    cb = fig.colorbar(im, ax=a, shrink=0.6, pad=0.01)
    cb.set_label("Share of chases won (centre = 50%)")
    b = axes[1]
    b.barh(range(len(share_hi)), share_hi.values, color=[LOST if y >= 2023 else "#E9A27C" for y in share_hi.index], height=0.7)
    for i, v in enumerate(share_hi.values):
        b.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=8.5)
    b.set_xlim(0, max(share_hi.values) + 0.12)
    b.set_xlabel("Share of chases needing 10+ an over")
    b.grid(axis="x", color="#EEF1F3")
    _panel(b, "B", "High-pressure chases")
    stats["share_rrr10_first"] = float(share_hi.iloc[:5].mean())
    stats["share_rrr10_last"] = float(share_hi[share_hi.index >= 2023].mean())
    fig.suptitle("Time check | Season × pressure heatmap: in every season, more pressure means fewer wins; since 2023 many more chases start under high pressure",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    _save(fig, folder, "fig19_season_pressure_heatmap.png", out)
    return out, stats
