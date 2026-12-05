"""Figures for reports/wp2-readout-controls/summary.md (descriptive only).
Run: nice -n 19 .venv/bin/python <this file>   (from the repo root)
Inputs: reports/wp2-readout-controls/final_runs.csv.gz (trees_ro, a5_ro)
        reports/wp2-screening/final_runs.csv.gz (a1, a4, a5 and the Boolean tasks)
Scoring: run_score and holm imported from scripts/make_screening.py; the test is
the rule's (one-sided Mann-Whitney U, Holm over the budgets 1e9 and 1e10 within
the task, adjusted p < 0.05 and lower median; a task counts at >= 1 budget).
"""
import importlib.util, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("ms", ROOT / "scripts/make_screening.py")
ms = importlib.util.module_from_spec(spec); spec.loader.exec_module(ms)
B = [1e9, 1e10]
N_TRAIN = 256

ro = pd.read_csv(ROOT / "reports/wp2-readout-controls/final_runs.csv.gz")
sc = pd.read_csv(ROOT / "reports/wp2-screening/final_runs.csv.gz")
sc = sc[sc.budget.isin(B)]

def kind(task):
    return "mux" if task.startswith("mux") else "parity" if task.startswith("parity") else "comp"
def score(df):
    return [ms.run_score(r, {"task": {"kind": kind(r["task"])}, "budget": r["budget"]}) for _, r in df.iterrows()]
ro["err"] = score(ro); sc["err"] = score(sc)
boolean = sc[sc.task.map(kind) != "comp"]
stand = boolean[boolean.arm.isin(["a1", "a5"])].copy()
stand["arm"] = stand.arm.map({"a1": "trees_ro", "a5": "a5_ro"})
allr = pd.concat([ro, sc, stand], ignore_index=True)
REG = sorted(ro.task.unique()); BOOL = sorted(boolean.task.unique())
assert len(REG) == 48 and len(BOOL) == 4
assert (ro.groupby(["arm", "task", "budget"]).size() == 10).all()

def p_less(x, y):
    if len(x) and len(y) and np.unique(np.concatenate([x, y])).size > 1:
        return mannwhitneyu(x, y, alternative="less").pvalue
    return 1.0

def compare(a, b, tasks):
    """Per task: budgets at which a beats b and b beats a; ratio of medians a/b per budget."""
    out = []
    for t in tasks:
        g = allr[allr.task == t]
        xs = [g[(g.arm == a) & (g.budget == bb)].err.values for bb in B]
        ys = [g[(g.arm == b) & (g.budget == bb)].err.values for bb in B]
        assert all(len(v) == 10 for v in xs + ys), (a, b, t)
        pa = ms.holm([p_less(x, y) for x, y in zip(xs, ys)])
        pb = ms.holm([p_less(y, x) for x, y in zip(xs, ys)])
        row = {"task": t}
        for i, bb in enumerate(B):
            mx, my = np.median(xs[i]), np.median(ys[i])
            row[f"a_{bb:g}"] = bool(pa[i] < 0.05 and mx < my)
            row[f"b_{bb:g}"] = bool(pb[i] < 0.05 and my < mx)
            row[f"ratio_{bb:g}"] = mx / my if my > 0 else np.nan
            row[f"lower_{bb:g}"] = mx < my
        row["a_wins"] = row["a_1e+09"] or row["a_1e+10"]
        row["b_wins"] = row["b_1e+09"] or row["b_1e+10"]
        out.append(row)
    d = pd.DataFrame(out)
    m = d.task.str.extract(r"comp_L(\d)_R(\d)_n([\d.]+)_i0")
    d["L"], d["R"], d["noise"] = m[0], m[1], m[2]
    return d

def line(a, b, d):
    s = f"{a} vs {b}: {a} beats on {int(d.a_wins.sum())}, {b} beats on {int(d.b_wins.sum())} of {len(d)}"
    for bb in B:
        r = d[f"ratio_{bb:g}"]
        s += (f" | {bb:g}: wins {int(d[f'a_{bb:g}'].sum())}/{int(d[f'b_{bb:g}'].sum())}, median ratio {r.median():.3g}"
              f" (IQR {r.quantile(.25):.3g}-{r.quantile(.75):.3g}), lower median on {int(d[f'lower_{bb:g}'].sum())},"
              f" within x2 on {int(((r >= .5) & (r <= 2)).sum())}")
    return s

print("== 1. Rule reproduced from the two tables ==")
d = compare("a5_ro", "trees_ro", REG + BOOL)
print("a5_ro beats:", int(d.a_wins.sum()), "of 52; regression", int(d.a_wins[:48].sum()), "; Boolean", int(d.a_wins[48:].sum()))
print("trees_ro beats:", int(d.b_wins.sum()), "of 52; regression", int(d.b_wins[:48].sum()), "; Boolean", int(d.b_wins[48:].sum()))
print("both directions on the same task:", int((d.a_wins & d.b_wins).sum()), list(d.task[d.a_wins & d.b_wins]))
print("neither:", int((~d.a_wins & ~d.b_wins).sum()))
dr = d[:48]
print(line("a5_ro", "trees_ro", dr))
print("a5_ro wins at both budgets:", int((dr["a_1e+09"] & dr["a_1e+10"]).sum()), "; trees_ro at both:", int((dr["b_1e+09"] & dr["b_1e+10"]).sum()))
print("G2's own criterion would need both budgets here (2 of 2).")

print("\n== 2. By levels, reuse, noise (48 regression tasks; a5_ro vs trees_ro) ==")
for col in ["L", "R", "noise"]:
    for v, g in dr.groupby(col):
        print(f"{col}={v}: n={len(g)}, a5_ro beats {int(g.a_wins.sum())}, trees_ro beats {int(g.b_wins.sum())}, "
              f"median ratio a5_ro/trees_ro 1e9 {g['ratio_1e+09'].median():.3g}, 1e10 {g['ratio_1e+10'].median():.3g}")
print("L x R cells (3 noise levels each): a5_ro wins / trees_ro wins")
print(dr.groupby(["L", "R"]).apply(lambda g: f"{int(g.a_wins.sum())}/{int(g.b_wins.sum())}", include_groups=False).unstack().to_string())

print("\n== 3. New arms against the screening arms (48 regression tasks) ==")
cmp = {}
for new in ["trees_ro", "a5_ro"]:
    for ref in ["a1", "a4", "a5"]:
        cmp[new, ref] = c = compare(new, ref, REG)
        print(line(new, ref, c))
for ref in ["a1"]:
    print(line("a4", ref, compare("a4", ref, REG)))
    print(line("a5", ref, compare("a5", ref, REG)))
print("trees_ro vs a1 by L/R/noise:")
c = cmp["trees_ro", "a1"]
for col in ["L", "R", "noise"]:
    print("  ", col, {v: f"{int(g.a_wins.sum())}/{len(g)} wins, ratio1e10 {g['ratio_1e+10'].median():.3g}" for v, g in c.groupby(col)})
print("tasks where trees_ro does not beat a1:", list(c.task[~c.a_wins]))
print("tasks where a1 beats trees_ro:", list(c.task[c.b_wins]))
c = cmp["trees_ro", "a4"]
print("trees_ro vs a4 by L:", {v: f"t {int(g.a_wins.sum())} / a4 {int(g.b_wins.sum())}, ratio1e10 {g['ratio_1e+10'].median():.3g}" for v, g in c.groupby("L")})
print("trees_ro vs a4 by R:", {v: f"t {int(g.a_wins.sum())} / a4 {int(g.b_wins.sum())}, ratio1e10 {g['ratio_1e+10'].median():.3g}" for v, g in c.groupby("R")})

print("\n== 4. Lowest median test MSE among a1, a4, a5, trees_ro, a5_ro per task ==")
five = allr[allr.arm.isin(["a1", "a4", "a5", "trees_ro", "a5_ro"]) & allr.task.isin(REG)]
med = five.groupby(["task", "budget", "arm"]).err.median().unstack()
for bb in B:
    print(f"{bb:g}:", med.xs(bb, level="budget").idxmin(axis=1).value_counts().to_dict())
print("median over tasks of the task medians:")
print(med.groupby("budget").median().to_string(float_format=lambda v: f"{v:.3g}"))

print("\n== 5. Size, cost, evaluations (48 regression tasks, all runs) ==")
both = pd.concat([ro, sc[sc.arm.isin(["a1", "a4", "a5"]) & sc.task.isin(REG)]], ignore_index=True)
both["cost_per_case"] = both.units / both.evals / N_TRAIN   # mean nodes per training case per evaluated program
both["wall_h"] = both.wall / 3600
g = both.groupby(["arm", "budget"])
t = pd.DataFrame({"runs": g.size(), "size_med": g.model_size.median(), "size_max": g.model_size.max(),
                  "size>=450": g.model_size.apply(lambda s: int((s >= 450).sum())),
                  "stored_med": g.model_stored.median(), "depth_med": g.model_depth.median(),
                  "cost_case_med": g.cost_per_case.median(), "evals_med": g.evals.median(),
                  "gens_med": g.generations.median(), "pop": g.pop_size.median(),
                  "units_max": g.units.max(), "wall_h_total": g.wall_h.sum(), "wall_h_max": g.wall_h.max()})
print(t.to_string(float_format=lambda v: f"{v:.4g}"))
print("over budget:", int((both.units > both.budget).sum()))
print("CPU-hours, readout controls main runs:", round(ro.wall.sum() / 3600, 1),
      {a: round(v / 3600, 1) for a, v in ro.groupby("arm").wall.sum().items()})
print("non-finite test_mse in new runs:", int((~np.isfinite(ro.test_mse)).sum()))
