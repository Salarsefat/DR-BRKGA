#!/usr/bin/env python3
"""Statistics of the version-2 test phase.

    python scripts/analyze_v2.py        # reads results/test, writes results/stats and paper/generated

Writes CSV tables to results/stats, LaTeX tables to paper/generated and every number that
the manuscript quotes to paper/generated/values.json (key -> formatted string; the
manuscript refers to a value as \\V{key}, and scripts/build_paper.py fails on an unknown
key).  Parts whose inputs do not exist yet are skipped, so the script can run while the
test phase is still in progress.  Certificates, fault injection and the incompatibility
test are computed by scripts/certify_v2.py, scripts/fault_injection_v2.py and
scripts/feasibility_v2.py and summarised here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ralb.analysis as an  # noqa: E402

RUNS = ROOT / "results" / "test"
STATS = ROOT / "results" / "stats"
GEN = ROOT / "paper" / "generated"
ALG = yaml.safe_load((ROOT / "configs" / "algorithms_v2.yaml").read_text())
# methods of the frozen campaign that the manuscript does not report (configs/report_v2.yaml)
EXCLUDE = set((yaml.safe_load((ROOT / "configs" / "report_v2.yaml").read_text()) or {})
              .get("exclude") or [])


def reported(label):
    return str(label).split("/")[0] not in EXCLUDE


for _key in ("main", "native"):
    ALG[_key] = [a for a in ALG[_key] if reported(a["label"])]
PRIMARY = ALG["primary"]
SETS = ["T1", "T2", "T3", "T4", "T5"]
DR = ["DR-Greedy"] + [k for k in ("DR-BRKGA", "DR-GWO", "DR-PSO") if k != PRIMARY] + [PRIMARY]
GROUPS = [("List heuristics", ["RR", "MCT", "MinMin", "MaxMin"]),
          ("Metaheuristics on VM indices", ["GA", "PSO", "ABC", "GWO", "GWO-REF", "NSGA-II"]),
          ("Local search without decoder", ["HeurLS"]),
          ("Decoder framework", DR)]
GROUPS = [(g, [lab for lab in labs if reported(lab)]) for g, labs in GROUPS]
ORDER = [lab for _, labs in GROUPS for lab in labs]
OTHERS = [lab for lab in ORDER if lab != PRIMARY]
NAME = {"MinMin": "Min-Min", "MaxMin": "Max-Min"}
METS = ["fitness", "ms_ratio", "rt_ratio", "cost_ratio", "fexp_ratio", "rel", "util", "di"]
FMT = {"fitness": "%.4f", "ms_ratio": "%.3f", "rt_ratio": "%.3f", "cost_ratio": "%.3f",
       "fexp_ratio": "%.2f", "rel": "%.3f", "util": "%.3f", "di": "%.3f"}
WNAMES = ["equal", "w_ms", "w_rt", "w_cost", "w_fe", "w_util"]
V: dict[str, str] = {}


NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
       "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen"]


def nm(lab):
    return NAME.get(lab, lab)


def _and(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def have(*names):
    return all((RUNS / n / "runs.csv").exists() for n in names)


def load(name):
    d = pd.read_csv(RUNS / name / "runs.csv")
    return d[d.label.map(reported)].reset_index(drop=True)


def fmt_p(p):
    if not np.isfinite(p):
        return "--"
    if p < 1e-4:
        return "$<10^{-4}$"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def sci(x):
    """1.3e-45 -> $1.3\\times10^{-45}$"""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    return f"${x / 10 ** e:.1f}\\times10^{{{e}}}$"


def ci(values, seed=0):
    m, lo, hi = an.bootstrap_ci(np.asarray(values, float), n_boot=10000, seed=seed)
    return m, lo, hi


def pct_lower(tab, a, b):
    """Per-instance percentage by which column a is below column b (positive = a lower)."""
    return 100.0 * (tab[b] - tab[a]) / tab[b]


def pairwise(df, labels, target, metric="fitness"):
    """Wilcoxon signed-rank tests of `target` against every other label (paired by
    instance, Holm-adjusted), wins/losses and the median per-instance A12."""
    tab = an.instance_means(df, metric)[labels]
    pw = an.pairwise_vs(tab, target, metric).set_index("vs")
    pw["a12"] = [float(an.per_instance_a12(df, target, o, metric).median()) for o in pw.index]
    return pw


# ------------------------------------------------------------------ main comparison
def part_main():
    if not have(*[f"main_{s}" for s in SETS]):
        return None
    dfs = {s: load(f"main_{s}") for s in SETS}
    tabs = {s: {m: an.instance_means(dfs[s], m)[ORDER] for m in METS} for s in SETS}
    pools = {"S": ["T1", "T2", "T3"], "L": ["T4", "T5"], "A": SETS}
    for key, members in pools.items():
        tabs[key] = {m: pd.concat([tabs[s][m] for s in members]) for m in METS}
        dfs[key] = pd.concat([dfs[s] for s in members])
    rows, tests = [], []
    for s in SETS + list(pools):
        t = tabs[s]
        rk = an.average_ranks(t["fitness"], "fitness")
        V[f"n.inst.{s}"] = str(len(t["fitness"]))
        V[f"n.runs.{s}"] = f"{len(dfs[s]):,}"
        for lab in ORDER:
            V[f"rank.{s}.{lab}"] = f"{rk[lab]:.2f}"
            row = {"set": s, "label": lab, "rank": rk[lab]}
            for m in METS:
                row[m] = t[m][lab].mean()
                V[f"main.{s}.{m}.{lab}"] = FMT[m] % row[m]
            for m in ("ms_ratio", "rt_ratio", "cost_ratio"):
                V[f"pct.{s}.{m}.{lab}"] = "%.1f" % (100 * (row[m] - 1))
            rows.append(row)
        cr = t["cost_ratio"].drop(columns="RR").mean()
        V[f"costspread.{s}"] = "%.1f" % (100 * (cr.max() - cr.min()))
        fm = t["fitness"].mean()
        V[f"gapbest.{s}"] = "%.2f" % (100 * (fm[PRIMARY] / fm.min() - 1))
        V[f"bestF.{s}"] = nm(fm.idxmin())
        V[f"bestrank.{s}"] = nm(rk.idxmin())
        V[f"spreadDR.{s}"] = "%.2f" % (100 * (fm[DR[1:]].max() / fm[DR[1:]].min() - 1))
        chi, p = an.friedman(t["fitness"])
        V[f"fried.{s}.chi"] = f"{chi:.1f}"
        V[f"fried.{s}.p"] = sci(p)
        pw = pairwise(dfs[s], ORDER, PRIMARY)
        for o in OTHERS:
            r = pw.loc[o]
            V[f"wl.{s}.{o}"] = f"{int(r.better)}/{int(r.worse)}"
            V[f"win.{s}.{o}"] = str(int(r.better))
            V[f"p.{s}.{o}"] = fmt_p(r.p_holm)
            V[f"a12.{s}.{o}"] = f"{r.a12:.2f}"
            # the same advantage on the scale of e^F (weighted geometric mean of the QoS
            # ratios), on which the certified gaps are measured
            V[f"geoadv.{s}.{o}"] = "%.1f" % (100 * np.expm1(t["fitness"][o] - t["fitness"][PRIMARY]).mean())
            tests.append({"set": s, "vs": o, **r.to_dict()})
            for m in METS:
                hib = m in an.HIGHER_IS_BETTER
                d = -pct_lower(t[m], PRIMARY, o) if hib else pct_lower(t[m], PRIMARY, o)
                mm, lo, hi = ci(d.values)
                V[f"imp.{s}.{m}.{o}"] = f"{mm:.1f}"
                V[f"implo.{s}.{m}.{o}"] = f"{lo:.1f}"
                V[f"imphi.{s}.{m}.{o}"] = f"{hi:.1f}"
                V[f"imp2.{s}.{m}.{o}"] = f"{mm:.2f}"
        # runner-up outside the decoder framework, by mean fitness
        out = [lab for lab in ORDER if lab not in DR]
        best_out = t["fitness"][out].mean().idxmin()
        V[f"bestout.{s}"] = nm(best_out)
        V[f"bestout.{s}.F"] = "%.4f" % t["fitness"][best_out].mean()
    V["spreadDR.max"] = "%.2f" % max(float(V[f"spreadDR.{s}"]) for s in SETS)
    words = ["none", "one", "two", "three", "four", "five"]
    first = [s for s in SETS if V[f"bestrank.{s}"] == nm(PRIMARY)]
    V["nbest.sets"] = words[len(first)]
    V["nbest.sets.list"] = ", ".join(first)
    V["nbestF.sets"] = words[sum(V[f"bestF.{s}"] == nm(PRIMARY) for s in SETS)]
    # position of the BRKGA control by average rank on each set (for the change report)
    ordinal = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}
    bypos = {}
    for s in SETS:
        ranks = pd.Series({lab: float(V[f"rank.{s}.{lab}"]) for lab in ORDER})
        pos = int(ranks.rank(method="min")["DR-BRKGA"])
        V[f"rankpos.{s}.DR-BRKGA"] = str(pos)
        bypos.setdefault(pos, []).append(s)
    V["rankpos.DR-BRKGA.text"] = _and([f"{ordinal.get(k, str(k) + 'th')} on {_and(v)}"
                                       for k, v in sorted(bypos.items())])
    # the seven seeds (DR-Greedy) against the 1,010-evaluation local search without decoder
    better = [s for s in SETS if tabs[s]["fitness"]["DR-Greedy"].mean()
              <= tabs[s]["fitness"]["HeurLS"].mean()]
    V["greedy.le.heurls"] = words[len(better)]
    vm = GROUPS[1][1]
    V["greedy.lt.vm"] = words[sum(tabs[s]["fitness"]["DR-Greedy"].mean()
                                  < tabs[s]["fitness"][vm].mean().min() for s in SETS)]
    V["greedy.le.heurls.list"] = ", ".join(better)
    for s in SETS + list(pools):
        d = pct_lower(tabs[s]["fitness"], "DR-Greedy", "HeurLS")
        V[f"greedy.adv.heurls.{s}"] = f"{d.mean():.1f}"
        V[f"greedy.wl.heurls.{s}"] = (f"{int((tabs[s]['fitness']['DR-Greedy'] < tabs[s]['fitness']['HeurLS']).sum())}/"
                                       f"{int((tabs[s]['fitness']['DR-Greedy'] > tabs[s]['fitness']['HeurLS']).sum())}")
    for s in SETS + list(pools):
        V[f"a12min.{s}"] = "%.2f" % min(float(V[f"a12.{s}.{o}"]) for o in OTHERS
                                        if o not in ("DR-BRKGA", "DR-GWO", "DR-PSO"))
        for o in OTHERS:
            V[f"loss.{s}.{o}"] = V[f"wl.{s}.{o}"].split("/")[1]
    summ = pd.DataFrame(rows)
    summ.to_csv(STATS / "summary_main.csv", index=False)
    tt = pd.DataFrame(tests)
    tt.to_csv(STATS / "tests_main.csv", index=False)
    # largest Holm-adjusted p-value of the primary against the methods that are not
    # searchers of the framework, on the sets with enough instances for a test
    sel = tt[tt.set.isin(["T1", "T2", "T3", "T4"]) & ~tt.vs.isin(DR[1:])]
    V["pmax.out"] = fmt_p(sel.p_holm.max())
    V["pmax.out.vs"] = nm(sel.loc[sel.p_holm.idxmax(), "vs"])
    V["pmax.out.set"] = sel.loc[sel.p_holm.idxmax(), "set"]
    full = [o for o in OTHERS if o not in DR and V[f"loss.A.{o}"] == "0"]
    V["nfull.out"] = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight",
                      "nine", "ten", "eleven"][len(full)]
    V["notfull.out"] = ", ".join(nm(o) for o in OTHERS if o not in DR and o not in full)
    V["n.methods"] = str(len(ORDER))
    out = [o for o in ORDER if o not in DR]
    V["n.methods.word"] = NUM[len(ORDER)]
    V["n.methods.Word"] = NUM[len(ORDER)].capitalize()
    V["n.out"], V["n.out.word"] = str(len(out)), NUM[len(out)]
    V["n.vm.word"] = NUM[len(GROUPS[1][1])]
    V["n.vmdirect.word"] = NUM[len([x for x in GROUPS[1][1] if x != "NSGA-II"])]
    V["n.vmdirect.Word"] = V["n.vmdirect.word"].capitalize()
    V["n.vmdirect.list"] = _and([nm(x) for x in GROUPS[1][1] if x != "NSGA-II"])
    # comparisons of the primary with the methods outside the framework and with its seeds
    V["n.cmp.word"] = NUM[len(out) + 1]
    # the metaheuristic on VM indices with the lowest mean fitness, per set and pool
    for s in SETS + list(pools):
        fm = tabs[s]["fitness"][GROUPS[1][1]].mean()
        V[f"vmbest.{s}"] = nm(fm.idxmin())
        V[f"vmbest.{s}.F"] = "%.4f" % fm.min()
        V[f"vmbest.{s}.ms"] = "%.3f" % tabs[s]["ms_ratio"][GROUPS[1][1]].mean().min()
        V[f"vmbest.{s}.ms.label"] = nm(tabs[s]["ms_ratio"][GROUPS[1][1]].mean().idxmin())
    V["n.runs.main"] = V["n.runs.A"]
    # run times (seconds per run)
    wall = pd.concat([dfs[s] for s in SETS]).groupby(["label", "n", "m"]).wall_s.mean()
    wall.rename("wall_s").reset_index().to_csv(STATS / "wall_main.csv", index=False)
    for (lab, n, m), w in wall.items():
        V[f"wall.{n}.{lab}"] = (f"{1000 * w:.0f}~ms" if w < 0.0995 else
                                f"{w:.2f}~s" if w < 9.95 else f"{w:.1f}~s")
    table_main(summ)
    table_qos(summ)
    table_tests()
    return dfs, tabs


def bold_best(vals, fmt, lower=True):
    v = np.array([float(fmt % x) for x in vals])
    best = v.min() if lower else v.max()
    return [(r"\textbf{" + fmt % x + "}") if float(fmt % x) == best else fmt % x for x in vals]


def table_main(summ):
    heads = " & ".join(rf"\multicolumn{{2}}{{c}}{{{s}}}" for s in SETS)
    lines = [r"\begin{tabular}{l" + "rr" * len(SETS) + "}", r"\toprule",
             " & " + heads + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(SETS))),
             "Method & " + " & ".join(["$F$", "rank"] * len(SETS)) + r" \\", r"\midrule"]
    cells = {}
    for s in SETS:
        sm = summ[summ.set == s].set_index("label").loc[ORDER]
        cells[s] = (bold_best(sm.fitness.values, "%.4f"), bold_best(sm["rank"].values, "%.2f"))
    for gi, (gname, labs) in enumerate(GROUPS):
        lines.append(rf"\multicolumn{{{1 + 2 * len(SETS)}}}{{l}}{{\emph{{{gname}}}}} \\")
        for lab in labs:
            k = ORDER.index(lab)
            row = [x for s in SETS for x in (cells[s][0][k], cells[s][1][k])]
            name = r"\textbf{" + nm(lab) + "}" if lab == PRIMARY else nm(lab)
            lines.append(name + " & " + " & ".join(row) + r" \\")
        if gi < len(GROUPS) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_main.tex").write_text("\n".join(lines) + "\n")


def table_qos(summ):
    cols = [("ms_ratio", "MS/MS$^*$", True), ("rt_ratio", r"RT/RT$^*$", True),
            ("cost_ratio", "C/C$^*$", True), ("fexp_ratio", "FE/FE$^*$", True),
            ("util", "$U$", False)]
    pools = [("S", "T1--T3 (seven VMs)"), ("L", "T4--T5 (40 and 100 VMs)")]
    lines = [r"\begin{tabular}{l" + "r" * (len(cols) * len(pools)) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{{len(cols)}}}{{c}}{{{t}}}" for _, t in pools) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + len(cols) * k}-{1 + len(cols) * (k + 1)}}}"
                      for k in range(len(pools))),
             "Method & " + " & ".join([h for _, h, _ in cols] * len(pools)) + r" \\", r"\midrule"]
    cells = {}
    for key, _ in pools:
        sm = summ[summ.set == key].set_index("label").loc[ORDER]
        cells[key] = [bold_best(sm[c].values, FMT[c], lower) for c, _, lower in cols]
    for gi, (gname, labs) in enumerate(GROUPS):
        lines.append(rf"\multicolumn{{{1 + len(cols) * len(pools)}}}{{l}}{{\emph{{{gname}}}}} \\")
        for lab in labs:
            k = ORDER.index(lab)
            row = [cells[key][c][k] for key, _ in pools for c in range(len(cols))]
            name = r"\textbf{" + nm(lab) + "}" if lab == PRIMARY else nm(lab)
            lines.append(name + " & " + " & ".join(row) + r" \\")
        if gi < len(GROUPS) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_qos.tex").write_text("\n".join(lines) + "\n")


def table_tests():
    lines = [r"\begin{tabular}{l" + "rr" * len(SETS) + "r}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{s}}}" for s in SETS) + r" & All \\",
             " ".join(rf"\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(SETS)))
             + rf" \cmidrule(lr){{{2 + 2 * len(SETS)}-{2 + 2 * len(SETS)}}}",
             f"{nm(PRIMARY)} vs. & " + " & ".join(["W/L", r"$p_{\mathrm{Holm}}$"] * len(SETS))
             + r" & W/L \\", r"\midrule"]
    for lab in OTHERS:
        row = [x for s in SETS for x in (V[f"wl.{s}.{lab}"], V[f"p.{s}.{lab}"])]
        lines.append(nm(lab) + " & " + " & ".join(row) + " & " + V[f"wl.A.{lab}"] + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_tests.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ convergence
def part_convergence(dfs):
    """Mean best-so-far fitness on the 80-task T1 instances (mean over instances of the
    mean over runs), after 10 evaluations and at the end of the budget."""
    f = RUNS / "main_T1" / "conv.npy"
    if dfs is None or not f.exists():
        return
    # the convergence array is aligned with the complete run table, not the reported subset
    df, conv = pd.read_csv(RUNS / "main_T1" / "runs.csv"), np.load(f)
    assert len(df) == len(conv)
    sel = (df.n == 80).values
    rows, raw = [], {}
    for lab in ORDER:
        m = sel & (df.label == lab).values
        c = pd.DataFrame(conv[m]).groupby(df.instance[m].values).mean().mean(axis=0).values
        V[f"conv.start.{lab}"] = "%.3f" % c[0]
        V[f"conv.final.{lab}"] = "%.4f" % c[-1]
        raw[lab] = float(c[-1])
        rows.append({"label": lab, **{f"e{10 * (k + 1)}": v for k, v in enumerate(c)}})
    pd.DataFrame(rows).to_csv(STATS / "convergence_T1_n80.csv", index=False)
    idx = [lab for lab in GROUPS[1][1]]
    st = [float(V[f"conv.start.{lab}"]) for lab in idx]
    V["conv.start.min"], V["conv.start.max"] = "%.2f" % min(st), "%.2f" % max(st)
    fin = {lab: raw[lab] for lab in idx}
    lo, hi = min(fin, key=fin.get), max(fin, key=fin.get)
    V["conv.final.vmin"], V["conv.final.vmin.label"] = "%.4f" % fin[lo], nm(lo)
    V["conv.final.vmax"], V["conv.final.vmax.label"] = "%.4f" % fin[hi], nm(hi)
    V["conv.greedy"] = V["conv.final.DR-Greedy"]
    files = sorted(STATS.glob("certificates*.csv"))
    if files:
        cert = pd.concat([pd.read_csv(x) for x in files]).drop_duplicates("instance")
        c80 = cert[(cert.set == "T1") & (cert.n == 80)]
        if len(c80):
            V["conv.lb"] = "%.4f" % c80.lb.mean()
            V["conv.n"] = str(len(c80))
            # share of the distance between the seeds and the bound that the search closes
            lb = float(c80.lb.mean())
            V["conv.closed"] = "%.0f" % (100 * (raw["DR-Greedy"] - raw[PRIMARY])
                                         / (raw["DR-Greedy"] - lb))


# ------------------------------------------------------------------ sequencing effect
def part_native(tabs):
    if tabs is None or not have(*[f"native_{s}" for s in SETS]):
        return
    base = [lab for lab in ORDER if lab not in DR and lab not in ("HeurLS", "NSGA-II")]
    nat = {}
    for s in SETS:
        d = load(f"native_{s}")
        d["label"] = d.label.str.replace("/native", "", regex=False)
        nat[s] = {m: an.instance_means(d, m)[base] for m in ("fitness", "rt_ratio", "ms_ratio")}
    pools = {"S": ["T1", "T2", "T3"], "L": ["T4", "T5"], "A": SETS}
    for key, members in pools.items():
        nat[key] = {m: pd.concat([nat[s][m] for s in members]) for m in nat["T1"]}
    rows = []
    for s in SETS + list(pools):
        fn, fs = nat[s]["fitness"], tabs[s]["fitness"]
        for b in base:
            gain = 100 * (fn[b] - fs[b]) / fn[b]                 # fitness reduction from SPT
            adv_n = 100 * (fn[b] - fs[PRIMARY]) / fn[b]          # primary vs native baseline
            adv_s = 100 * (fs[b] - fs[PRIMARY]) / fs[b]          # primary vs SPT baseline
            r = {"set": s, "label": b, "F_native": fn[b].mean(), "F_spt": fs[b].mean(),
                 "rt_native": nat[s]["rt_ratio"][b].mean(), "rt_spt": tabs[s]["rt_ratio"][b].mean()}
            for k, v in (("gain", gain), ("adv_native", adv_n), ("adv_spt", adv_s)):
                mm, lo, hi = ci(v.values)
                r[k], r[k + "_lo"], r[k + "_hi"] = mm, lo, hi
                V[f"seq.{s}.{k}.{b}"] = f"{mm:.1f}"
                V[f"seq.{s}.{k}lo.{b}"] = f"{lo:.1f}"
                V[f"seq.{s}.{k}hi.{b}"] = f"{hi:.1f}"
            V[f"seq.{s}.share.{b}"] = "%.0f" % (100 * (1 - r["adv_spt"] / r["adv_native"]))
            V[f"seq.{s}.Fnat.{b}"] = f"{r['F_native']:.4f}"
            V[f"seq.{s}.Fspt.{b}"] = f"{r['F_spt']:.4f}"
            V[f"seq.{s}.RTnat.{b}"] = f"{r['rt_native']:.3f}"
            V[f"seq.{s}.RTspt.{b}"] = f"{r['rt_spt']:.3f}"
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(STATS / "sequencing_effect.csv", index=False)
    V["seq.nbase.word"] = NUM[len(base)]
    # table: seven-VM sets and large sets side by side
    lines = [r"\begin{tabular}{l" + "rrrr" * 2 + "}", r"\toprule",
             r" & \multicolumn{4}{c}{T1--T3 (seven VMs)} & \multicolumn{4}{c}{T4--T5 (40 and 100 VMs)} \\",
             r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
             "Baseline & " + " & ".join([r"$F$ native", r"$F$ SPT", r"adv.\ native", r"adv.\ SPT"] * 2)
             + r" \\", r"\midrule"]
    for b in base:
        row = []
        for key in ("S", "L"):
            r = res[(res.set == key) & (res.label == b)].iloc[0]
            row += [f"{r.F_native:.4f}", f"{r.F_spt:.4f}", f"{r.adv_native:.1f}", f"{r.adv_spt:.1f}"]
        lines.append(nm(b) + " & " + " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_sequencing.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ certified gaps
def gap_pct(f, lb):
    """Percentage by which the weighted geometric mean of the QoS ratios exceeds its bound."""
    return 100.0 * np.expm1(f - lb)


def part_certificates(tabs):
    files = sorted(STATS.glob("certificates*.csv"))
    if tabs is None or not files:
        return
    cert = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("instance")
    cert = cert.set_index("instance")
    if len(cert) < sum(len(tabs[s]["fitness"]) for s in SETS):
        return                                   # certificates still being computed
    rows = []
    pools = {"S": ["T1", "T2", "T3"], "L": ["T4", "T5"], "A": SETS}
    for s in SETS + list(pools):
        members = pools.get(s, [s])
        c = cert[cert.set.isin(members)]
        ft = pd.concat([tabs[m]["fitness"] for m in members]).loc[c.index]
        V[f"cert.{s}.n"] = str(len(c))
        V[f"cert.{s}.root"] = "%.2f" % gap_pct(c.incumbent, c.root_lb).mean()
        V[f"cert.{s}.best"] = "%.2f" % gap_pct(c.incumbent, c.lb).mean()
        V[f"cert.{s}.bestmax"] = "%.2f" % gap_pct(c.incumbent, c.lb).max()
        V[f"cert.{s}.lps"] = "%.0f" % c.lps.mean()
        V[f"cert.{s}.sec"] = "%.0f" % c.seconds.mean()
        for lab in ORDER:
            g = gap_pct(ft[lab], c.lb)
            V[f"cert.{s}.gap.{lab}"] = "%.2f" % g.mean()
            V[f"cert.{s}.gapmed.{lab}"] = "%.2f" % g.median()
            V[f"cert.{s}.gapmax.{lab}"] = "%.2f" % g.max()
            V[f"cert.{s}.within1.{lab}"] = str(int((g <= 1.0).sum()))
            V[f"cert.{s}.within2.{lab}"] = str(int((g <= 2.0).sum()))
            rows.append({"set": s, "label": lab, "gap_mean": g.mean(), "gap_median": g.median(),
                         "gap_max": g.max(), "within_1pct": int((g <= 1.0).sum()), "n": len(c)})
        gp = gap_pct(ft[PRIMARY], c.lb)
        # the metaheuristic on VM indices with the smallest mean gap on this set
        vmgap = {lab: gap_pct(ft[lab], c.lb).mean() for lab in GROUPS[1][1]}
        vb = min(vmgap, key=vmgap.get)
        V[f"cert.{s}.vmbest"] = nm(vb)
        V[f"cert.{s}.vmbest.gap"] = "%.2f" % vmgap[vb]
        # how many times the gap of the primary the metaheuristics on VM indices leave
        ratios = [gap_pct(ft[lab], c.lb).mean() / gp.mean() for lab in GROUPS[1][1]]
        V[f"cert.{s}.ratiomin"] = "%.1f" % min(ratios)
        V[f"cert.{s}.ratiomax"] = "%.1f" % max(ratios)
    pd.DataFrame(rows).to_csv(STATS / "certified_gaps.csv", index=False)
    # by batch size on the seven-VM sets
    c = cert[cert.set.isin(["T1", "T2", "T3"])]
    ft = pd.concat([tabs[m]["fitness"] for m in ("T1", "T2", "T3")]).loc[c.index]
    byn = pd.DataFrame({"set": c.set, "n": c.n, "root": gap_pct(c.incumbent, c.root_lb),
                        "best": gap_pct(c.incumbent, c.lb),
                        **{lab: gap_pct(ft[lab], c.lb) for lab in ORDER}})
    byn.groupby(["set", "n"]).mean().to_csv(STATS / "certified_gaps_by_n.csv")
    show = [PRIMARY, "DR-Greedy", "HeurLS", "MaxMin", "GA", "NSGA-II"]
    lines = [r"\begin{tabular}{lrrr" + "r" * len(show) + "r}", r"\toprule",
             r" & & \multicolumn{2}{c}{Best-known schedule} & "
             rf"\multicolumn{{{len(show)}}}{{c}}{{Mean gap of the method's mean fitness (\%)}} & \\",
             rf"\cmidrule(lr){{3-4}} \cmidrule(lr){{5-{4 + len(show)}}}",
             "Set & Inst. & relaxation & certificate & " + " & ".join(nm(x) for x in show)
             + rf" & $\le$1\,\% \\", r"\midrule"]
    for s in SETS:
        lines.append(f"{s} & {V[f'cert.{s}.n']} & {V[f'cert.{s}.root']} & {V[f'cert.{s}.best']} & "
                     + " & ".join(V[f"cert.{s}.gap.{x}"] for x in show)
                     + f" & {V[f'cert.{s}.within1.{PRIMARY}']}/{V[f'cert.{s}.n']}" + r" \\")
    lines += [r"\midrule",
              f"All & {V['cert.A.n']} & {V['cert.A.root']} & {V['cert.A.best']} & "
              + " & ".join(V[f"cert.A.gap.{x}"] for x in show)
              + f" & {V[f'cert.A.within1.{PRIMARY}']}/{V['cert.A.n']}" + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_certificates.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ ablation
ABL_SLUG = {"- local search": "ls", "- seeding": "seed", "- re-linearised seeds": "relin",
            "- trade-off genes": "genes", "- guard-free band": "band", "- load guard": "guard",
            "- RCL choice keys": "rcl", "- QoS score (ECT)": "ect", "- SPT sequencing": "spt",
            "- guided search (random keys)": "search", "- decoder (direct)": "direct",
            "version 1 (DR-BRKGA)": "v1"}
ABL_TEX = {"ls": r"$-$ local search", "seed": r"$-$ all seeds",
           "relin": r"$-$ re-linearised seeds", "genes": r"$-$ trade-off genes",
           "band": r"$-$ guard-free band", "guard": r"$-$ load guard",
           "rcl": r"$-$ RCL choice keys", "ect": r"$-$ QoS score (ECT instead)",
           "spt": r"$-$ SPT (index order instead)", "search": r"$-$ swarm (random keys instead)",
           "direct": r"$-$ decoder (VM indices instead)", "v1": "Version 1 (DR-BRKGA)"}


def _ablation(df, pre, csv):
    full = f"{PRIMARY} (full)"
    labels = [a["label"] for a in ALG["ablation"]]
    tab = {m: an.instance_means(df, m)[labels] for m in ("fitness", "ms_ratio", "rt_ratio",
                                                          "fexp_ratio", "util")}
    f = tab["fitness"]
    V[pre + ".n"] = str(len(f))
    V[pre + ".full.F"] = "%.4f" % f[full].mean()
    for m in ("ms_ratio", "rt_ratio", "fexp_ratio", "util"):
        V[f"{pre}.full.{m}"] = FMT[m] % tab[m][full].mean()
    pw = an.pairwise_vs(f, full, "fitness").set_index("vs")
    sets = f.index.str[:2]
    rows = []
    for lab in labels[1:]:
        k = ABL_SLUG[lab]
        d = 100 * (f[lab] / f[full] - 1)
        mm, lo, hi = ci(d.values)
        r = pw.loc[lab]
        row = {"variant": lab, "slug": k, "F": f[lab].mean(), "dF": mm, "lo": lo, "hi": hi,
               "better": int(r.better), "worse": int(r.worse), "p_holm": r.p_holm}
        V[f"{pre}.{k}.F"] = "%.4f" % row["F"]
        V[f"{pre}.{k}.dF"] = f"{mm:+.2f}"
        V[f"{pre}.{k}.adF"] = f"{abs(mm):.2f}"
        V[f"{pre}.{k}.lo"] = f"{lo:+.2f}"
        V[f"{pre}.{k}.hi"] = f"{hi:+.2f}"
        V[f"{pre}.{k}.wl"] = f"{int(r.better)}/{int(r.worse)}"
        V[f"{pre}.{k}.win"] = str(int(r.better))
        V[f"{pre}.{k}.p"] = fmt_p(r.p_holm)
        for s in ("T1", "T2", "T3"):
            row[f"dF_{s}"] = d[sets == s].mean()
            V[f"{pre}.{k}.dF.{s}"] = f"{row[f'dF_{s}']:+.2f}"
        for m in ("ms_ratio", "rt_ratio", "fexp_ratio", "util"):
            row[m] = tab[m][lab].mean()
            V[f"{pre}.{k}.{m}"] = FMT[m] % row[m]
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(STATS / csv, index=False)
    small = res[res.slug.isin(["ls", "relin", "band", "guard", "rcl"])]
    V[pre + ".small.max"] = "%.2f" % small.dF.abs().max()
    V[pre + ".small.pmin"] = "%.2f" % (np.floor(100 * small.p_holm.min()) / 100)
    return res


def part_ablation():
    if not have("ablation"):
        return
    res = _ablation(load("ablation"), "abl", "ablation.csv")
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r" & & \multicolumn{4}{c}{$\Delta F$ (\%)} & & & \\", r"\cmidrule(lr){3-6}",
             r"Variant & $F$ & all & T1 & T2 & T3 & 95\,\% CI (all) & W/L & $p_{\mathrm{Holm}}$ \\",
             r"\midrule",
             rf"\textbf{{{nm(PRIMARY)}}} (full) & {V['abl.full.F']} & -- & -- & -- & -- & -- & -- & -- \\"]
    for r in res.itertuples():
        lines.append(f"{ABL_TEX[r.slug]} & {r.F:.4f} & {r.dF:+.2f} & {r.dF_T1:+.2f} & {r.dF_T2:+.2f} & "
                     f"{r.dF_T3:+.2f} & [{r.lo:+.2f}, {r.hi:+.2f}] & {r.better}/{r.worse} & "
                     f"{fmt_p(r.p_holm)}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_ablation.tex").write_text("\n".join(lines) + "\n")


def part_posthoc():
    """Ablation under reliability-heavy weights, run after the test results were known
    (configs/experiments_posthoc.yaml, results/posthoc)."""
    f = ROOT / "results" / "posthoc" / "ablation_w_fe" / "runs.csv"
    if not f.exists():
        return
    res = _ablation(pd.read_csv(f), "ablfe", "ablation_w_fe.csv")
    eff = res[res.slug.isin(["ls", "relin", "band", "guard", "rcl"])].set_index("slug")
    V["ablfe.small.sig"] = ", ".join(k for k in eff.index if eff.loc[k, "p_holm"] < 0.05)
    V["ablfe.small.nsig"] = str(int((eff.p_holm < 0.05).sum()))


# ------------------------------------------------------------------ weights and budget
def subset_main(dfs, ns=(20, 50, 80)):
    d = pd.concat([dfs[s] for s in ("T1", "T2", "T3")])
    return d[d.n.isin(ns)]


def part_weights(dfs):
    if dfs is None or not have(*WNAMES[1:]):
        return
    rows = []
    for wn in WNAMES:
        d = subset_main(dfs) if wn == "equal" else load(wn)
        f = an.instance_means(d, "fitness")[ORDER]
        rk = an.average_ranks(f, "fitness")
        pw = pairwise(d, ORDER, PRIMARY)
        V[f"w.{wn}.n"] = str(len(f))
        out = [lab for lab in ORDER if lab not in DR]
        bo = f[out].mean().idxmin()
        V[f"w.{wn}.bestout"] = nm(bo)
        V[f"w.{wn}.bestout.F"] = "%.4f" % f[bo].mean()
        V[f"w.{wn}.bestout.wl"] = f"{int(pw.loc[bo].better)}/{int(pw.loc[bo].worse)}"
        V[f"w.{wn}.bestout.adv"] = "%.1f" % pct_lower(f, PRIMARY, bo).mean()
        V[f"w.{wn}.first"] = nm(rk.idxmin())
        for lab in ORDER:
            V[f"w.{wn}.rank.{lab}"] = f"{rk[lab]:.2f}"
            V[f"w.{wn}.F.{lab}"] = "%.4f" % f[lab].mean()
            rows.append({"weights": wn, "label": lab, "rank": rk[lab], "F": f[lab].mean()})
        for o in OTHERS:
            V[f"w.{wn}.wl.{o}"] = f"{int(pw.loc[o].better)}/{int(pw.loc[o].worse)}"
            V[f"w.{wn}.p.{o}"] = fmt_p(pw.loc[o].p_holm)
            V[f"w.{wn}.adv.{o}"] = "%.1f" % pct_lower(f, PRIMARY, o).mean()
        for m in ("ms_ratio", "rt_ratio", "fexp_ratio", "util"):
            t = an.instance_means(d, m)
            for lab in (PRIMARY, "GA", "HeurLS", "MaxMin"):
                V[f"w.{wn}.{m}.{lab}"] = FMT[m] % t[lab].mean()
    pd.DataFrame(rows).to_csv(STATS / "weights.csv", index=False)
    # summaries across the six weightings
    words = ["none", "one", "two", "three", "four", "five", "six"]
    res = pd.DataFrame(rows)
    rk = res.pivot(index="label", columns="weights", values="rank")[WNAMES]
    V["w.rankmin"] = "%.2f" % rk.loc[PRIMARY].min()
    V["w.rankmax"] = "%.2f" % rk.loc[PRIMARY].max()
    V["w.first.count"] = words[sum(V[f"w.{wn}.first"] == nm(PRIMARY) for wn in WNAMES)]
    searchers = DR[1:]
    V["w.top3.count"] = words[sum(set(rk[wn].nsmallest(3).index) == set(searchers) for wn in WNAMES)]
    nxt = rk.loc[["DR-Greedy", "HeurLS"]]
    V["w.next.min"], V["w.next.max"] = "%.1f" % nxt.values.min(), "%.1f" % nxt.values.max()
    adv = {wn: float(V[f"w.{wn}.bestout.adv"]) for wn in WNAMES}
    V["w.advmin"] = "%.1f" % min(adv.values())
    V["w.advmax5"] = "%.1f" % max(v for k, v in adv.items() if k != "w_fe")
    V["w.bestout.heurls.count"] = words[sum(V[f"w.{wn}.bestout"] == "HeurLS" for wn in WNAMES)]
    fm = res.pivot(index="label", columns="weights", values="F")[WNAMES]
    V["w.bestF.count"] = words[sum(fm[wn].idxmin() == PRIMARY for wn in WNAMES)]
    for wn in WNAMES:
        V[f"w.{wn}.bestF"] = nm(fm[wn].idxmin())


def part_budget(dfs):
    if dfs is None or not have("budget_5x", "budget_25x"):
        return
    stoch = [a["label"] for a in ALG["main"] if a["label"] not in
             ("RR", "MCT", "MinMin", "MaxMin", "DR-Greedy")]
    d1, d5, d25 = subset_main(dfs), load("budget_5x"), load("budget_25x")
    f1 = an.instance_means(d1, "fitness")[stoch]
    f5 = an.instance_means(d5, "fitness")[stoch]
    f25 = an.instance_means(d25, "fitness")[stoch]
    rows = []
    for lab in stoch:
        g5 = 100 * (f1[lab] - f5[lab]) / f1[lab]
        g25 = 100 * (f1[lab].loc[f25.index] - f25[lab]) / f1[lab].loc[f25.index]
        V[f"b.1.F.{lab}"] = "%.4f" % f1[lab].mean()
        V[f"b.5.F.{lab}"] = "%.4f" % f5[lab].mean()
        V[f"b.5.gain.{lab}"] = "%.2f" % g5.mean()
        V[f"b50.1.F.{lab}"] = "%.4f" % f1[lab].loc[f25.index].mean()
        V[f"b50.5.F.{lab}"] = "%.4f" % f5[lab].loc[f25.index].mean()
        V[f"b50.25.F.{lab}"] = "%.4f" % f25[lab].mean()
        V[f"b50.25.gain.{lab}"] = "%.2f" % g25.mean()
        rows.append({"label": lab, "F_1x": f1[lab].mean(), "F_5x": f5[lab].mean(),
                     "F_1x_n50": f1[lab].loc[f25.index].mean(),
                     "F_5x_n50": f5[lab].loc[f25.index].mean(), "F_25x_n50": f25[lab].mean(),
                     "gain_5x_pct": g5.mean(), "gain_25x_pct": g25.mean()})
    pd.DataFrame(rows).to_csv(STATS / "budget.csv", index=False)
    V["b.n"], V["b50.n"] = str(len(f5)), str(len(f25))
    for name, d, f in (("5", d5, f5), ("25", d25, f25)):
        pw = pairwise(d, stoch, PRIMARY)
        for o in stoch:
            if o != PRIMARY:
                V[f"b.{name}.wl.{o}"] = f"{int(pw.loc[o].better)}/{int(pw.loc[o].worse)}"
                V[f"b.{name}.p.{o}"] = fmt_p(pw.loc[o].p_holm)
        # does any method with the larger budget reach the primary's 1,010-evaluation level?
        base = f1[PRIMARY].loc[f.index]
        for o in stoch:
            V[f"b.{name}.below1x.{o}"] = str(int((f[o] < base).sum()))
        rk = an.average_ranks(f, "fitness")
        V[f"b.{name}.first"] = nm(rk.idxmin())
        for o in stoch:
            V[f"b.{name}.rank.{o}"] = "%.2f" % rk[o]
    vm = GROUPS[1][1]                               # metaheuristics on VM indices
    g5 = {lab: float(V[f"b.5.gain.{lab}"]) for lab in stoch}
    g25 = {lab: float(V[f"b50.25.gain.{lab}"]) for lab in stoch}
    V["b.5.gainmin.vm"] = "%.1f" % min(g5[x] for x in vm)
    V["b.5.gainmax.vm"] = "%.1f" % max(g5[x] for x in vm)
    V["b.5.gainmax.dr"] = "%.2f" % max(g5[x] for x in DR[1:])
    V["b50.25.gainmax.dr"] = "%.2f" % max(g25[x] for x in DR[1:])
    best = f25[vm].mean().idxmin()
    V["b50.25.bestvm"] = nm(best)
    V["b50.25.bestvm.F"] = "%.4f" % f25[best].mean()
    V["b50.25.bestvm.below1x"] = V[f"b.25.below1x.{best}"]
    out25 = [x for x in stoch if x not in DR]
    bo = f25[out25].mean().idxmin()
    V["b50.25.bestout"] = nm(bo)
    V["b50.25.bestout.F"] = "%.4f" % f25[bo].mean()
    V["b50.25.bestout.below1x"] = V[f"b.25.below1x.{bo}"]
    V["b50.25.top3"] = "yes" if set(f25.mean().nsmallest(3).index) == set(DR[1:]) else "no"
    V["b.5.top3"] = "yes" if set(f5.mean().nsmallest(3).index) == set(DR[1:]) else "no"


# ------------------------------------------------------------------ rolling horizon
def part_online():
    if not have("online"):
        return
    d = load("online")
    V["on.streams"] = str(d.stream.nunique())
    V["on.tasks"] = str(int(d.n.iloc[0]))
    V["on.batchmean"] = "%.1f" % d.batch_mean.mean()
    rows = []
    for key, sub in [("all", d)] + [(f"{ld:g}", g) for ld, g in d.groupby("load")]:
        fb = sub.pivot_table(index="stream", columns="label", values="F_batch", aggfunc="mean")[ORDER]
        rs = sub.pivot_table(index="stream", columns="label", values="resp_mean", aggfunc="mean")[ORDER]
        fe = sub.pivot_table(index="stream", columns="label", values="fexp_ratio", aggfunc="mean")[ORDER]
        co = sub.pivot_table(index="stream", columns="label", values="cost_ratio", aggfunc="mean")[ORDER]
        p95 = sub.pivot_table(index="stream", columns="label", values="resp_p95", aggfunc="mean")[ORDER]
        rkF, rkR = an.average_ranks(fb, "fitness"), an.average_ranks(rs, "fitness")
        for lab in ORDER:
            rel = 100 * (rs[lab] / rs[PRIMARY] - 1)
            V[f"on.{key}.F.{lab}"] = "%.4f" % fb[lab].mean()
            V[f"on.{key}.resp.{lab}"] = "%.2f" % rs[lab].mean()
            V[f"on.{key}.p95.{lab}"] = "%.2f" % p95[lab].mean()
            V[f"on.{key}.resprel.{lab}"] = f"{rel.mean():+.1f}"
            V[f"on.{key}.fe.{lab}"] = "%.2f" % fe[lab].mean()
            V[f"on.{key}.cost.{lab}"] = "%.3f" % co[lab].mean()
            V[f"on.{key}.rankF.{lab}"] = "%.2f" % rkF[lab]
            V[f"on.{key}.rankR.{lab}"] = "%.2f" % rkR[lab]
            rows.append({"load": key, "label": lab, "F_batch": fb[lab].mean(),
                         "resp_mean": rs[lab].mean(), "resp_rel_pct": rel.mean(),
                         "resp_p95": p95[lab].mean(), "fexp_ratio": fe[lab].mean(),
                         "cost_ratio": co[lab].mean(), "rank_F": rkF[lab], "rank_resp": rkR[lab]})
        if key == "all":
            pwF = an.pairwise_vs(fb, PRIMARY, "fitness").set_index("vs")
            pwR = an.pairwise_vs(rs, PRIMARY, "fitness").set_index("vs")
            for o in OTHERS:
                V[f"on.wlF.{o}"] = f"{int(pwF.loc[o].better)}/{int(pwF.loc[o].worse)}"
                V[f"on.pF.{o}"] = fmt_p(pwF.loc[o].p_holm)
                V[f"on.wlR.{o}"] = f"{int(pwR.loc[o].better)}/{int(pwR.loc[o].worse)}"
                V[f"on.pR.{o}"] = fmt_p(pwR.loc[o].p_holm)
                V[f"on.winF.{o}"], V[f"on.lossF.{o}"] = str(int(pwF.loc[o].better)), str(int(pwF.loc[o].worse))
                V[f"on.winR.{o}"], V[f"on.lossR.{o}"] = str(int(pwR.loc[o].better)), str(int(pwR.loc[o].worse))
                # failure exposure and response time of the other method relative to the primary
                V[f"on.ferel.{o}"] = "%.0f" % (100 * (fe[o].mean() / fe[PRIMARY].mean() - 1))
                V[f"on.resprel.abs.{o}"] = "%.1f" % abs((100 * (rs[o] / rs[PRIMARY] - 1)).mean())
            V["on.bestF"] = nm(rkF.idxmin())
            V["on.bestR"] = nm(rkR.idxmin())
            vm = GROUPS[1][1]
            V["on.resp.vmmin"] = "%.2f" % rs[vm].mean().min()
            V["on.resp.vmmin.label"] = nm(rs[vm].mean().idxmin())
            V["on.pR.vmmax"] = fmt_p(max(pwR.loc[o].p_holm for o in vm))
            V["on.winR.vmmin"] = str(min(int(pwR.loc[o].better) for o in vm))
    res = pd.DataFrame(rows)
    res.to_csv(STATS / "online.csv", index=False)
    loads = sorted(d.load.unique())
    lines = [r"\begin{tabular}{l" + "rr" * len(loads) + "rrr}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{load {ld:g}}}" for ld in loads)
             + r" & \multicolumn{3}{c}{all streams} \\",
             " ".join(rf"\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(loads)))
             + rf" \cmidrule(lr){{{2 + 2 * len(loads)}-{4 + 2 * len(loads)}}}",
             "Method & " + " & ".join([r"$\bar F_{\mathrm{b}}$", r"RT (s)"] * len(loads))
             + r" & rank $\bar F_{\mathrm{b}}$ & rank RT & W/L \\", r"\midrule"]
    for gi, (gname, labs) in enumerate(GROUPS):
        for lab in labs:
            row = [x for ld in loads for x in (V[f"on.{ld:g}.F.{lab}"], V[f"on.{ld:g}.resp.{lab}"])]
            row += [V[f"on.all.rankF.{lab}"], V[f"on.all.rankR.{lab}"],
                    "--" if lab == PRIMARY else V[f"on.wlF.{lab}"]]
            name = r"\textbf{" + nm(lab) + "}" if lab == PRIMARY else nm(lab)
            lines.append(name + " & " + " & ".join(row) + r" \\")
        if gi < len(GROUPS) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_online.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ methods not reported
def part_excluded():
    """What the reporting decision of configs/report_v2.yaml changes, for README.md, the
    change report and the experiment log (keys excl.*; the manuscript uses none of them).
    Reads the unfiltered run tables."""
    if not EXCLUDE or not have(*[f"main_{s}" for s in SETS]):
        return
    vm = dict(GROUPS)["Metaheuristics on VM indices"]
    tabs = {s: an.instance_means(pd.read_csv(RUNS / f"main_{s}" / "runs.csv"), "fitness")
            for s in SETS}
    for k, lab in enumerate(sorted(EXCLUDE)):
        if any(lab not in tabs[s] for s in SETS):
            continue
        pre = "excl" if k == 0 else f"excl{k + 1}"
        allt = pd.concat([tabs[s] for s in SETS])
        large = pd.concat([tabs[s] for s in ("T4", "T5")])
        V[f"{pre}.n.inst"] = str(len(allt))
        V[f"{pre}.n.L"] = str(len(large))
        V[f"{pre}.wins.primary"] = str(int((allt[lab] < allt[PRIMARY]).sum()))
        V[f"{pre}.beats.vm"] = str(int((allt[lab] < allt[vm].min(axis=1)).sum()))
        V[f"{pre}.beats.vm.L"] = str(int((large[lab] < large[vm].min(axis=1)).sum()))
        for o in ("MCT", "MaxMin", "HeurLS"):
            V[f"{pre}.beats.{o}.L"] = str(int((large[lab] < large[o]).sum()))
        for s in SETS:
            V[f"{pre}.F.{s}"] = "%.4f" % tabs[s][lab].mean()
            V[f"{pre}.adv.{s}"] = "%.1f" % pct_lower(tabs[s], PRIMARY, lab).mean()


# ------------------------------------------------------------------ files of other scripts
def part_external():
    for name in ("fault_injection_values.json", "feasibility_values.json",
                 "cloudsim_values.json", "design_values.json", "timing_values.json",
                 "paper_values.json"):
        f = STATS / name
        if f.exists():
            V.update(json.loads(f.read_text()))
    # spread of single run times: slowest over fastest repetition, for runs of 2-100 ms
    f = STATS / "timing.csv"
    if f.exists():
        t = pd.read_csv(f)
        if {"min_s", "max_s"} <= set(t.columns):
            short = t[(t.wall_s >= 0.002) & (t.wall_s < 0.1)]
            q = short.max_s / short.min_s
            V["time.jitter.max"] = "%.1f" % q.max()
            V["time.jitter.med"] = "%.1f" % q.median()
            V["time.jitter.cells"] = str(len(short))


def main():
    STATS.mkdir(parents=True, exist_ok=True)
    GEN.mkdir(parents=True, exist_ok=True)
    V["primary"] = nm(PRIMARY)
    got = part_main()
    dfs, tabs = got if got else (None, None)
    part_convergence(dfs)
    part_native(tabs)
    part_certificates(tabs)
    part_ablation()
    part_posthoc()
    part_weights(dfs)
    part_budget(dfs)
    part_online()
    part_excluded()
    part_external()
    (GEN / "values.json").write_text(json.dumps(V, indent=0, sort_keys=True))
    print(f"{len(V)} values -> {GEN / 'values.json'}")


if __name__ == "__main__":
    main()
