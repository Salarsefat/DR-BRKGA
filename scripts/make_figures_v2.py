#!/usr/bin/env python3
"""Data figures of the version-2 manuscript (Figures 3-7).

    python scripts/make_figures_v2.py            # writes paper/figures/fig3..fig7 (PNG, 400 dpi)

Every figure is drawn from the files in results/test, results/stats and results/validation.
The drawing functions take loaded tables and return a matplotlib figure, so they can also
be called one at a time (the figures of the manuscript were saved that way, each followed
by a layout check).  Width: 6.3 in (the text width of the manuscript); text sizes 9/8/7 pt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ralb.analysis as an  # noqa: E402

RUNS, STATS, VAL = ROOT / "results" / "test", ROOT / "results" / "stats", ROOT / "results" / "validation"
FIGS = ROOT / "paper" / "figures"
PRIMARY = yaml.safe_load((ROOT / "configs" / "algorithms_v2.yaml").read_text())["primary"]
WIDTH = 6.3
NAME = {"MinMin": "Min-Min", "MaxMin": "Max-Min"}
# methods of the frozen campaign that the manuscript does not report (configs/report_v2.yaml)
EXCLUDE = set((yaml.safe_load((ROOT / "configs" / "report_v2.yaml").read_text()) or {})
              .get("exclude") or [])
ORDER = [x for x in ["RR", "MCT", "MinMin", "MaxMin", "GA", "PSO", "ABC", "GWO", "GWO-REF",
                     "NSGA-II", "HeurLS", "DR-Greedy", "DR-BRKGA", "DR-GWO", "DR-PSO"]
         if x not in EXCLUDE]
# one colour and one marker per method in every figure; the primary method is the only
# saturated warm colour, the other decoder methods share a blue family, baselines are muted
# (every colour reaches a contrast of at least 3:1 on white)
COLOR = {"DR-PSO": "#C8102E", "DR-BRKGA": "#1F5FA8", "DR-GWO": "#5B8FCF", "DR-Greedy": "#12355B",
         "HeurLS": "#2E7D5B", "MaxMin": "#7A5C99", "MinMin": "#A588BE", "MCT": "#777777",
         "RR": "#949494", "GA": "#8A6D3B", "PSO": "#B08D57", "ABC": "#A59271", "GWO": "#6F7F8F",
         "GWO-REF": "#3D4B59", "NSGA-II": "#9A7B6A"}
MARKER = {"DR-PSO": "o", "DR-BRKGA": "s", "DR-GWO": "D", "DR-Greedy": "^", "HeurLS": "v",
          "MaxMin": "P", "MinMin": "X", "MCT": "<", "RR": ">", "GA": "p", "PSO": "h", "ABC": "*",
          "GWO": "d", "GWO-REF": "8", "NSGA-II": "H"}


def nm(lab):
    return NAME.get(lab, lab)


def text_color(lab, target=4.5):
    """Series colour darkened until it reaches a 4.5:1 contrast on white (for labels)."""
    from matplotlib.colors import to_rgb

    def lum(rgb):
        c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    rgb = np.array(to_rgb(COLOR[lab]))
    for k in np.linspace(1.0, 0.2, 41):
        if 1.05 / (lum(rgb * k) + 0.05) >= target:
            return tuple(rgb * k)
    return (0.0, 0.0, 0.0)


def style():
    """Plain-matplotlib equivalent of the house style used for the manuscript figures."""
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "savefig.dpi": 400, "savefig.bbox": "tight", "figure.dpi": 100,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.grid": False})


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def t_interval(v):
    """Half-width of the 95 % t-interval of the mean."""
    from scipy import stats
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else 0.0


# ------------------------------------------------------------------ Figure 3
FIG3_METRICS = [("makespan", "Makespan"), ("rt", "Mean response time"), ("util", "Utilisation"),
                ("cost", "Cost"), ("fexp", "Failure exposure"), ("fitness", "Fitness $F$")]


def metric_differences(df, show):
    """Per-instance percentage difference of each method in `show` from the primary method
    (instance means over runs): table indexed by (label, n, instance)."""
    cols = [m for m, _ in FIG3_METRICS]
    inst = df.groupby(["label", "n", "instance"])[cols].mean()
    base = inst.loc[PRIMARY]
    parts = []
    for lab in show:
        d = 100.0 * (inst.loc[lab] - base) / base
        parts.append(d.assign(label=lab).set_index("label", append=True))
    return pd.concat(parts).reorder_levels(["label", "n", "instance"])


def fig_metrics(df, show=("GA", "MaxMin", "HeurLS", "DR-Greedy")):
    """Six panels against batch size on T1: per-instance percentage difference of four
    methods from the primary method (means over 10 instances, 95 % t-intervals)."""
    diff = metric_differences(df, show)
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH - 0.12, 3.6), layout="constrained")
    ns = sorted(diff.index.get_level_values("n").unique())
    off = np.linspace(-1.4, 1.4, len(show))
    for k, (ax, (met, title)) in enumerate(zip(axes.ravel(), FIG3_METRICS)):
        ax.axhline(0, color=COLOR[PRIMARY], lw=1.4, zorder=1)
        for o, lab in zip(off, show):
            g = diff.loc[lab][met].groupby("n")
            mean, half = g.mean().loc[ns], g.apply(t_interval).loc[ns]
            ax.errorbar(np.array(ns) + o, mean, yerr=half, color=COLOR[lab], marker=MARKER[lab],
                        ms=3.6, lw=0.9, elinewidth=0.7, capsize=0, zorder=2, label=nm(lab),
                        markeredgecolor="white", markeredgewidth=0.4)
        ax.set_title(title)
        ax.set_xticks(ns)
        ax.margins(x=0.04, y=0.08)
        ax.grid(axis="y", lw=0.4, color="#DDDDDD", zorder=0)
        if k >= 3:
            ax.set_xlabel("Tasks per batch $n$")
        letter(ax, "abcdef"[k], dx=-0.14)
    fig.supylabel(f"Difference from {nm(PRIMARY)} (%)", fontsize=9)
    h, lbl = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLOR[PRIMARY], lw=1.4)] + h
    fig.legend(h, [f"{nm(PRIMARY)} (zero line)"] + lbl, loc="outside lower center",
               ncols=len(show) + 1, handlelength=1.6, columnspacing=1.0)
    return fig


# ------------------------------------------------------------------ Figure 4
def fig_convergence(df, conv, lb_mean, n=80,
                    left=("ABC", "PSO", "GWO", "NSGA-II", "GA", "HeurLS", "DR-PSO"),
                    right=("HeurLS", "DR-GWO", "DR-BRKGA", "DR-PSO")):
    """Mean best-so-far fitness on the n-task T1 instances: mean over instances of the mean
    over runs, every 10 evaluations; lb_mean is the mean certified lower bound."""
    sel = (df.n == n).values
    x = 10 * np.arange(1, conv.shape[1] + 1)
    curves = {}
    for lab in set(left) | set(right):
        m = sel & (df.label == lab).values
        c = pd.DataFrame(conv[m]).groupby(df.instance[m].values).mean()
        curves[lab] = c.mean(axis=0).values
    greedy = df[sel & (df.label == "DR-Greedy").values].groupby("instance").fitness.mean().mean()
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH - 0.12, 3.3), layout="constrained")
    handles = {}
    for ax, labs in ((a, left), (b, right)):
        for lab in labs:
            focal = lab == PRIMARY
            (h,) = ax.plot(x, curves[lab], color=COLOR[lab], lw=1.6 if focal else 1.0,
                           zorder=3 if focal else 2, label=nm(lab),
                           marker=MARKER[lab], markevery=(4 + 3 * list(labs).index(lab), 20),
                           ms=3.6, markeredgecolor="white", markeredgewidth=0.4)
            handles.setdefault(lab, h)
        hb = ax.axhline(lb_mean, color="black", lw=0.9, ls=(0, (4, 2)), zorder=1)
        ax.set_xlabel("Fitness evaluations")
        ax.set_xlim(0, 1030)
        ax.grid(axis="y", lw=0.4, color="#DDDDDD", zorder=0)
    a.set_ylabel("Mean best-so-far fitness $F$")
    a.set_ylim(lb_mean - 0.015, max(curves[lab][2] for lab in left) * 1.02)
    span = curves["HeurLS"][0] - lb_mean
    b.set_ylim(lb_mean - 0.08 * span, curves["HeurLS"][0] + 0.06 * span)
    hg = b.axhline(greedy, color=COLOR["DR-Greedy"], lw=1.1, ls=":", zorder=1)
    order = [lab for lab in ORDER if lab in handles]
    fig.legend([handles[lab] for lab in order] + [hg, hb],
               [nm(lab) for lab in order] + ["DR-Greedy (seeds only)", "Certified lower bound"],
               loc="outside lower center", ncols=4, handlelength=2.2, columnspacing=1.4)
    letter(a, "a", dx=-0.16, dy=1.03)
    letter(b, "b", dx=-0.16, dy=1.03)
    return fig


# ------------------------------------------------------------------ Figure 5
def fig_gaps(gaps_small, gaps_large):
    """Certified optimality gaps (%) per method: one point per instance, median tick.
    gaps_small: instance x label table for T1-T3 (joint certificate); gaps_large: T4-T5
    (relaxation bound).  Methods are ordered by their median gap on T1-T3."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH - 0.12, 3.6), layout="constrained", sharey=True)
    order = gaps_small.median().sort_values().index.tolist()
    rng = np.random.default_rng(0)
    lo = min(float(gaps_small.min().min()), float(gaps_large.min().min()))
    hi = max(float(gaps_small.max().max()), float(gaps_large.max().max()))
    xlo, xhi = lo / 1.6, hi * 1.6
    ticks = [t for t in (0.001, 0.01, 0.1, 1, 10, 100, 1000) if xlo <= t <= xhi]
    for ax, g, title in ((axes[0], gaps_small, f"T1\u2013T3: 7 VMs, {len(gaps_small)} instances"),
                         (axes[1], gaps_large,
                          f"T4\u2013T5: 40 and 100 VMs, {len(gaps_large)} instances")):
        for y, lab in enumerate(order):
            v = g[lab].values
            jit = (rng.random(v.size) - 0.5) * 0.56
            focal = lab == PRIMARY
            ax.scatter(v, y + jit, s=5 if focal else 4, color=COLOR[lab], alpha=0.55, lw=0, zorder=2)
            ax.plot([np.median(v)] * 2, [y - 0.38, y + 0.38], color="black", lw=1.3, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(xlo, xhi)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.grid(axis="x", lw=0.4, color="#DDDDDD", zorder=0)
        ax.set_title(title)
        ax.set_xlabel("Certified gap to the lower bound (%)")
        ax.set_ylim(len(order) - 0.4, -0.6)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([nm(x) for x in order])
    for t, lab in zip(axes[0].get_yticklabels(), order):
        if lab == PRIMARY:
            t.set_fontweight("bold")
    letter(axes[0], "a", dx=-0.30, dy=1.03)
    letter(axes[1], "b", dx=-0.10, dy=1.03)
    return fig


# ------------------------------------------------------------------ Figure 6
def fig_sensitivity(weights, budget):
    """(a) average rank of every method under six weightings; (b) mean fitness against the
    evaluation budget on the 50-task instances."""
    wn = ["equal", "w_ms", "w_rt", "w_cost", "w_fe", "w_util"]
    wl = ["equal", "MS", "RT", "cost", "FE", "$U$"]
    piv = weights.pivot(index="label", columns="weights", values="rank")[wn]
    order = piv.mean(axis=1).sort_values().index.tolist()
    piv = piv.loc[order]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH - 0.12, 3.4), layout="constrained",
                               width_ratios=[1.15, 1])
    nmeth = piv.shape[0]
    im = a.imshow(piv.values, cmap="viridis_r", vmin=1, vmax=nmeth, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            a.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                   color="white" if v > nmeth / 2 else "black")
    a.set_xticks(range(len(wn)))
    a.set_xticklabels(wl)
    a.set_yticks(range(len(order)))
    a.set_yticklabels([nm(x) for x in order])
    for t, lab in zip(a.get_yticklabels(), order):
        if lab == PRIMARY:
            t.set_fontweight("bold")
    a.set_xlabel("Criterion weighted 0.6 (others 0.1)")
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=a, shrink=0.7, pad=0.02, ticks=[1, 5, 10, nmeth])
    cb.set_label("Average rank (1 = best)")
    cb.ax.invert_yaxis()
    x = [1, 5, 25]
    labs = ["ABC", "PSO", "GWO", "NSGA-II", "GA", "HeurLS", "DR-GWO", "DR-BRKGA", "DR-PSO"]
    ends = {}
    for lab in labs:
        r = budget[budget.label == lab].iloc[0]
        focal = lab == PRIMARY
        b.plot(x, [r.F_1x_n50, r.F_5x_n50, r.F_25x_n50], color=COLOR[lab], marker=MARKER[lab],
               ms=4.2 if focal else 3.4, lw=1.5 if focal else 0.9, zorder=3 if focal else 2,
               markeredgecolor="white", markeredgewidth=0.4)
        ends[lab] = float(r.F_25x_n50)
    b.set_xscale("log")
    b.set_xticks(x)
    b.set_xticklabels(["1,010", "5,050", "25,250"])
    b.minorticks_off()
    b.set_xlim(0.85, 140)
    b.margins(y=0.06)
    b.set_xlabel("Fitness evaluations per run")
    b.set_ylabel("Mean fitness $F$ ($n=50$)")
    # direct labels at the right end, spread apart where the curves end close together
    y0, y1 = b.get_ylim()
    # grid lines stop at the last budget, so that none runs through a label
    for yt in b.get_yticks():
        if y0 <= yt <= y1:
            b.plot([0.85, 27], [yt, yt], lw=0.4, color="#DDDDDD", zorder=0)
    b.set_ylim(y0, y1)
    gap = 0.052 * (y1 - y0)
    order = sorted(labs, key=lambda k: ends[k])
    pos = [ends[k] for k in order]
    for _ in range(200):
        moved = False
        for i in range(len(pos) - 1):
            d = pos[i + 1] - pos[i]
            if d < gap:
                shift = (gap - d) / 2
                pos[i] -= shift
                pos[i + 1] += shift
                moved = True
        low = y0 + 0.02 * (y1 - y0)
        if pos[0] < low:
            pos = [q + (low - pos[0]) for q in pos]
            moved = True
        if not moved:
            break
    for lab, yl in zip(order, pos):
        b.plot([25, 31], [ends[lab], yl], color=COLOR[lab], lw=0.5, zorder=1)
        b.text(32.5, yl, nm(lab), color=text_color(lab), fontsize=7, va="center", ha="left",
               fontweight="bold" if lab == PRIMARY else "normal")
    letter(a, "a", dx=-0.32, dy=1.02)
    letter(b, "b", dx=-0.20, dy=1.02)
    return fig


# ------------------------------------------------------------------ Figure 7
def fig_validation(fi, cs, show=("GWO", "GA", "MaxMin", "HeurLS", "DR-Greedy", "DR-PSO"),
                   ref_scale=10000):
    """(a) mean number of failures per batch under fault injection, one point per T1
    instance; (b) absolute makespan difference between CloudSim Plus and the analytic
    evaluator over all replayed schedules, native time units and lengths scaled by
    ref_scale (none of these differences is zero, so the log axis drops nothing)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH - 0.12, 2.7), layout="constrained",
                               width_ratios=[1.35, 1])
    tab = fi.pivot_table(index="instance", columns="label", values="failures_mc", aggfunc="mean")
    data = [tab[lab].values for lab in show]
    bp = a.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                   flierprops=dict(marker=".", ms=3, markeredgecolor="#555555"),
                   medianprops=dict(color="black", lw=1.2), whiskerprops=dict(lw=0.8),
                   capprops=dict(lw=0.8), boxprops=dict(lw=0.8))
    for patch, lab in zip(bp["boxes"], show):
        patch.set_facecolor(COLOR[lab])
        patch.set_alpha(0.75)
    a.set_xticks(range(1, len(show) + 1))
    a.set_xticklabels([nm(x) for x in show], rotation=30, ha="right")
    a.set_ylabel("Failures per batch")
    a.grid(axis="y", lw=0.4, color="#DDDDDD", zorder=0)
    cs = cs[cs.label.isin(ORDER)]                      # reported methods only
    d1 = (cs["ms_cs_1"] - cs.makespan).abs().values
    d2 = (cs[f"ms_cs_{ref_scale}"] - cs.makespan).abs().values
    bp = b.boxplot([d1, d2], widths=0.5, patch_artist=True, showfliers=True,
                   flierprops=dict(marker=".", ms=2, markeredgecolor="#555555"),
                   medianprops=dict(color="black", lw=1.2), whiskerprops=dict(lw=0.8),
                   capprops=dict(lw=0.8), boxprops=dict(lw=0.8))
    for patch in bp["boxes"]:
        patch.set_facecolor("#9AA7B4")
    b.set_yscale("log")
    b.set_ylim(1e-7, 1e3)
    b.set_yticks([1e-6, 1e-4, 1e-2, 1, 1e2])
    b.set_yticklabels([r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$", "1", r"$10^{2}$"])
    b.minorticks_off()
    b.set_xticks([1, 2])
    e = int(round(np.log10(ref_scale)))
    b.set_xticklabels(["native\ntime units", f"lengths scaled\nby $10^{{{e}}}$"])
    b.set_ylabel("|makespan difference| (s)")
    b.grid(axis="y", lw=0.4, color="#DDDDDD", zorder=0)
    letter(a, "a", dx=-0.17, dy=1.03)
    letter(b, "b", dx=-0.30, dy=1.03)
    return fig


def main():
    style()
    FIGS.mkdir(parents=True, exist_ok=True)
    df1 = pd.read_csv(RUNS / "main_T1" / "runs.csv")
    fig_metrics(df1).savefig(FIGS / "fig3_metrics_vs_tasks.png")
    cert = pd.concat([pd.read_csv(f) for f in sorted(STATS.glob("certificates*.csv"))])
    cert = cert.drop_duplicates("instance").set_index("instance")
    lb80 = cert[(cert.set == "T1") & (cert.n == 80)].lb.mean()
    fig_convergence(df1, np.load(RUNS / "main_T1" / "conv.npy"), lb80).savefig(FIGS / "fig4_convergence.png")
    gaps = {}
    for key, sets in (("small", ["T1", "T2", "T3"]), ("large", ["T4", "T5"])):
        f = pd.concat([an.instance_means(pd.read_csv(RUNS / f"main_{s}" / "runs.csv"), "fitness")
                       for s in sets])[ORDER]
        gaps[key] = 100 * np.expm1(f.sub(cert.lb.loc[f.index], axis=0))
    fig_gaps(gaps["small"], gaps["large"]).savefig(FIGS / "fig5_certified_gaps.png")
    fig_sensitivity(pd.read_csv(STATS / "weights.csv"),
                    pd.read_csv(STATS / "budget.csv")).savefig(FIGS / "fig6_sensitivity.png")
    fig_validation(pd.read_csv(VAL / "fault_injection_runs.csv"),
                   pd.read_csv(VAL / "cloudsim_comparison.csv")).savefig(FIGS / "fig7_validation.png")
    plt.close("all")
    print("figures ->", FIGS)


if __name__ == "__main__":
    main()
