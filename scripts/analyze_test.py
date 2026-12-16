#!/usr/bin/env python3
"""Statistical analysis of the test phase.

    python scripts/analyze_test.py --runs results/test --out results/stats

Writes statistical summaries to --out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ralb.analysis as an  # noqa: E402

MAIN = ["RR", "MCT", "MinMin", "MaxMin", "GA", "PSO", "ABC", "GWO", "GWO-REF",
        "DR-BRKGA", "DR-GWO", "DR-PSO"]
TARGET, REF = "DR-BRKGA", "GWO-REF"
METRICS = {"fitness": "Fitness $F$", "ms_ratio": "Makespan / MS$^*$",
           "rt_ratio": "Mean RT / RT$^*$", "cost_ratio": "Cost / Cost$^*$",
           "fexp_ratio": "FE / FE$^*$", "rel": "Reliability $R$", "util": "Utilisation $U$",
           "di": "Imbalance DI"}
SETS = ["T1", "T2", "T3", "T4"]


def boot_mean_ci(v, seed=0, n_boot=10000):
    m, lo, hi = an.bootstrap_ci(np.asarray(v, float), n_boot=n_boot, seed=seed)
    return m, lo, hi


def summary_table(df, labels):
    rows = []
    for met in METRICS:
        tab = an.instance_means(df, met)
        for lab in labels:
            if lab not in tab:
                continue
            m, lo, hi = boot_mean_ci(tab[lab].values)
            rows.append({"metric": met, "label": lab, "mean": m, "ci_lo": lo, "ci_hi": hi,
                         "sd_inst": tab[lab].std(ddof=1)})
    out = pd.DataFrame(rows)
    rk = an.average_ranks(an.instance_means(df, "fitness")[labels], "fitness")
    return out, rk


def tests_table(df, labels, target=TARGET):
    rows = []
    for met in METRICS:
        tab = an.instance_means(df, met)[labels]
        fr_stat, fr_p = an.friedman(tab)
        pw = an.pairwise_vs(tab, target, met)
        for _, r in pw.iterrows():
            a12 = an.per_instance_a12(df, target, r["vs"], met)
            rows.append({"metric": met, "vs": r["vs"], "n_inst": r["n_inst"],
                         "better": r["better"], "worse": r["worse"], "p": r["p"],
                         "p_holm": r["p_holm"], "a12_median": float(a12.median()),
                         "friedman_chi2": fr_stat, "friedman_p": fr_p})
    return pd.DataFrame(rows)


def improvement_table(df, target, others):
    rows = []
    for met in METRICS:
        tab = an.instance_means(df, met)
        for o in others:
            rel = an.relative_to(tab[[target, o]], o, met)[target]   # % better than o
            m, lo, hi = boot_mean_ci(rel.values)
            rows.append({"metric": met, "vs": o, "mean_pct": m, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "test"))
    ap.add_argument("--out", default=str(ROOT / "results" / "stats"))
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ main sets
    summ, ranks, tests = {}, {}, {}
    for s in SETS:
        df = pd.read_csv(runs / f"main_{s}" / "runs.csv")
        summ[s], ranks[s] = summary_table(df, MAIN)
        tests[s] = tests_table(df, MAIN)
        imp = improvement_table(df, TARGET, [l for l in MAIN if l != TARGET])
        summ[s].to_csv(out / f"summary_{s}.csv", index=False)
        ranks[s].rename("avg_rank").to_csv(out / f"ranks_{s}.csv")
        tests[s].to_csv(out / f"tests_{s}.csv", index=False)
        imp.to_csv(out / f"improvement_{s}.csv", index=False)

    # per-n breakdown on T1 (for line plots)
    df1 = pd.read_csv(runs / "main_T1" / "runs.csv")
    inst_means = df1.groupby(["label", "instance", "n"])[list(METRICS)].mean().reset_index()
    byn = inst_means.groupby(["label", "n"])[list(METRICS)].agg(["mean", "std", "count"])
    byn.columns = ["_".join(c) for c in byn.columns]
    byn.reset_index().to_csv(out / "byn_T1.csv", index=False)
    # n = 80 averages (the reference's Figs. 12-14 use 80 tasks)
    n80 = inst_means[inst_means.n == 80].groupby("label")[list(METRICS)].mean()
    n80.to_csv(out / "n80_T1.csv")

    # convergence on T1, n = 80, relative to the best final fitness seen per instance
    conv = np.load(runs / "main_T1" / "conv.npy")
    m80 = (df1.n == 80).values
    best = df1[m80].groupby("instance").fitness.min()
    rows = []
    for lab in ["GA", "PSO", "ABC", "GWO", "GWO-REF", "DR-BRKGA", "DR-GWO", "DR-PSO"]:
        sel = m80 & (df1.label == lab).values
        rel = conv[sel] / best.loc[df1.instance[sel]].values[:, None]
        q = np.quantile(rel, [0.25, 0.5, 0.75], axis=0)
        for k in range(conv.shape[1]):
            rows.append({"label": lab, "evals": 10 * (k + 1), "q25": q[0, k], "median": q[1, k],
                         "q75": q[2, k]})
    pd.DataFrame(rows).to_csv(out / "conv_T1_n80.csv", index=False)

    # -------------------------------------------------------------- ablation
    ab = pd.read_csv(runs / "ablation" / "runs.csv")
    full = "DR-BRKGA (full)"
    labs = list(dict.fromkeys(ab.label))
    tabf = an.instance_means(ab, "fitness")
    pw = an.pairwise_vs(tabf[labs], full, "fitness")
    rows = []
    for lab in labs:
        if lab == full:
            m = lo = hi = 0.0
        else:
            rel = an.relative_to(tabf[[full, lab]], full, "fitness")[lab]   # % better than full
            m, lo, hi = boot_mean_ci(rel.values)
        row = {"variant": lab, "mean_fitness": tabf[lab].mean(), "pct_vs_full": m,
               "ci_lo": lo, "ci_hi": hi}
        for met in ["ms_ratio", "rt_ratio", "fexp_ratio", "util"]:
            row[met] = an.instance_means(ab, met)[lab].mean()
        if lab != full:
            r = pw[pw.vs == lab].iloc[0]
            row.update({"better_full": r.better, "worse_full": r.worse, "p_holm": r.p_holm})
        rows.append(row)
    abl = pd.DataFrame(rows)
    abl.to_csv(out / "ablation.csv", index=False)

    # ------------------------------------------------------ sequencing control
    sc = pd.read_csv(runs / "seq_control" / "runs.csv")
    sc_sum, sc_rk = summary_table(sc, MAIN)
    sc_tests = tests_table(sc, MAIN)
    sc_sum.to_csv(out / "summary_seq_control.csv", index=False)
    sc_tests.to_csv(out / "tests_seq_control.csv", index=False)
    sc_rk.rename("avg_rank").to_csv(out / "ranks_seq_control.csv")
    sc_imp = improvement_table(sc, TARGET, [REF, "MinMin", "GA"])
    sc_imp.to_csv(out / "improvement_seq_control.csv", index=False)

    # ---------------------------------------------------- weight sensitivity
    wrows = []
    for ex in ["w_makespan", "w_response", "w_reliability"]:
        dw = pd.read_csv(runs / ex / "runs.csv")
        rk = an.average_ranks(an.instance_means(dw, "fitness")[MAIN], "fitness")
        tw = tests_table(dw, MAIN)
        tw.to_csv(out / f"tests_{ex}.csv", index=False)
        for lab in MAIN:
            row = {"weights": ex, "label": lab, "avg_rank": rk[lab]}
            for met in ["fitness", "ms_ratio", "rt_ratio", "fexp_ratio", "rel", "util"]:
                row[met] = an.instance_means(dw, met)[lab].mean()
            wrows.append(row)
    pd.DataFrame(wrows).to_csv(out / "weights.csv", index=False)

    # -------------------------------------------------------- budget 5x
    b5 = pd.read_csv(runs / "budget_5x" / "runs.csv")
    sub1 = df1[df1.instance.isin(b5.instance.unique())]
    brows = []
    for lab in sorted(b5.label.unique(), key=MAIN.index):
        f1 = an.instance_means(sub1, "fitness")[lab]
        f5 = an.instance_means(b5, "fitness")[lab]
        gain = 100.0 * ((f1 - f5) / f1)
        m, lo, hi = boot_mean_ci(gain.values)
        brows.append({"label": lab, "fitness_1x": f1.mean(), "fitness_5x": f5.mean(),
                      "gain_pct": m, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(brows).to_csv(out / "budget.csv", index=False)
    rk5 = an.average_ranks(an.instance_means(b5, "fitness"), "fitness")
    rk5.rename("avg_rank").to_csv(out / "ranks_budget_5x.csv")
    tests_table(b5, [l for l in MAIN if l in set(b5.label)]).to_csv(out / "tests_budget_5x.csv",
                                                                   index=False)

    print(f"wrote stats to {out}")


if __name__ == "__main__":
    main()
