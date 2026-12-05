"""Stage 0 of docs/weather-a4-plan.md (approved 5 December 2026): tuning of
`a4_noread`, the configs of 0a (isolation) and 0b (public benchmarks), the
ridge and LightGBM baselines, and rules R0a and R0b.

  python scripts/make_weather_stage0.py tuning
  python scripts/make_weather_stage0.py tuned --results results/stage0_tuning [--allow-partial]
  python scripts/make_weather_stage0.py fetch
  python scripts/make_weather_stage0.py write
  python scripts/make_weather_stage0.py baselines [--baselines reports/weather-stage0/baselines.csv]
  python scripts/make_weather_stage0.py test --results results/stage0_isolation
        --public results/stage0_public [--baselines ...] [--allow-partial]

tuning    writes configs/weather/stage0_tuning.yaml (300 runs): a4_noread,
          A4's 20 tuning configurations without the reads, the three synthetic
          tuning tasks (instances 100-102), seed indices 100-104, budget 1e10.
tuned     ranks the 20 configurations (median validation MSE per task, mean
          rank over the three) and writes configs/weather/a4_noread_tuned.yaml
          and reports/weather-stage0/tuning_ranks.csv, only if all 300 runs are
          present.
fetch     downloads the twelve PMLB sets into data/pmlb (git-ignored), with
          the existing loader (lmgp/bench/srbench.py).
write     needs a4_noread_tuned.yaml and the twelve sets. Writes
          - configs/weather/stage0_isolation.yaml (2,880 runs): A4 (tuned.yaml),
            a4_noread (its tuned setting) and trees_ro (readout_tuned.yaml) on
            the 48 synthetic cells, instance 1, budgets 1e9 then 1e10, seed
            indices 10-19; elements of 10 runs: 1-96 A4, 97-192 a4_noread,
            193-288 trees_ro;
          - configs/weather/stage0_isolation_k20.yaml (960 runs, descriptive),
            only if a4_noread's tuned k is not 20: the same with k = 20;
          - configs/weather/stage0_public.yaml (480 runs): A1, trees_ro,
            a4_noread and A4 on the twelve PMLB sets, seed indices 10-19 (the
            run's split seed, SRBench splits), budget 1e10 / 256 units per
            training case, population 1000 (the population of 1e10 on the
            synthetic tasks); one run per element: 1-120 A1, 121-240 trees_ro,
            241-360 a4_noread, 361-480 A4, sets in the plan's order, seeds
            within a set.
baselines ridge and LightGBM on the raw inputs, on the same splits (train for
          fitting, validation for the setting, test for the score).
test      applies R0a and R0b as fixed in the plan (section 2):
          The test is the readout controls': one-sided Mann-Whitney U on test
          MSE, 10 runs against 10, p below 0.05 and a better median; Holm over
          the two budgets in 0a (`rule_table` of make_readout_controls.py). A
          missing run gives INCOMPLETE.
          R0a: "If A4 beats a4_noread on at least 24 of 48 tasks, A4 is
          carried and the reads are credited. Otherwise a4_noread is carried."
          A task counts if A4 beats a4_noread at 1e9, at 1e10 or both.
          R0b: "The carried arm must (i) beat A1 on at least 6 of the 12 sets
          and lose on at most 2, and (ii) have a higher median test R2 than
          ridge on at least 9 of 12." A loss is A1 beating the carried arm by
          the same test. One budget per set, so Holm leaves p unchanged.
          Published SRBench medians (FEAT, MRGP, Operon, LGBM) are printed
          beside ours, with no rule.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmgp.run.a4_noread_tuning import ARM as NOREAD  # noqa: E402
from lmgp.run.a4_noread_tuning import NOREAD_TUNING_TASKS, configurations, tuning_batch  # noqa: E402
from lmgp.run.config import expand_batch, population_for_budget, run_id, task_label  # noqa: E402
from lmgp.run.tuning import rank_configs  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_scr = _load("make_screening")
_roc = _load("make_readout_controls")
run_score, stage1_tasks, rule_table = _scr.run_score, _scr.stage1_tasks, _roc.rule_table

OUT = ROOT / "configs" / "weather"
REPORT = ROOT / "reports" / "weather-stage0"
WP2 = ROOT / "configs" / "wp2"
BASELINES = REPORT / "baselines.csv"
PUBLISHED = ROOT / "data" / "srbench" / "black-box_results.feather"

# 0a
INSTANCE = 1
BUDGETS = [1e9, 1e10]
SEEDS = list(range(10, 20))  # seed-list indices 10-19, never used before
ISO_ARMS = ["a4", NOREAD, "trees_ro"]  # array order
R0A_THRESHOLD = 24

# 0b
SETS = ["1027_ESL", "227_cpu_small", "230_machine_cpu", "556_analcatdata_apnea2", "561_cpu",
        "529_pollen", "503_wind", "225_puma8NH", "197_cpu_act", "666_rmftsa_ladata", "547_no2", "560_bodyfat"]
PUB_ARMS = ["a1", "trees_ro", NOREAD, "a4"]  # array order
PER_CASE = 1e10 / 256  # units per training case: 1e10 on the synthetic tasks' 256 cases (3.9e7)
PUB_POP = population_for_budget(1e10)  # 1000, the population of 1e10 on the synthetic tasks
PUB_BUDGET_LABEL = "per_case"
R0B_WINS, R0B_MAX_LOSSES, R0B_RIDGE = 6, 2, 9
PUBLISHED_ALGS = ["FEAT", "MRGP", "Operon", "LGBM"]


def isolation_tasks() -> list[dict]:
    """The 48 synthetic cells on instance 1."""
    return [{**t, "instance": INSTANCE} for t in stage1_tasks() if t["kind"] == "comp"]


# ------------------------------------------------------------------ tuning --
def write_tuning():
    OUT.mkdir(parents=True, exist_ok=True)
    batch = tuning_batch()
    head = ("# Stage 0a tuning of a4_noread (docs/weather-a4-plan.md), generated by\n"
            "# scripts/make_weather_stage0.py from lmgp/run/a4_noread_tuning.py. 20 configurations x\n"
            "# 3 tuning tasks x 5 seeds at budget 1e10; elements of 5 runs (one configuration and task).\n")
    (OUT / "stage0_tuning.yaml").write_text(head + yaml.safe_dump(batch, sort_keys=False))
    print(f"{len(expand_batch(batch))} runs -> {OUT / 'stage0_tuning.yaml'}")


def tuned(results, allow_partial=False):
    runs = expand_batch(yaml.safe_load((OUT / "stage0_tuning.yaml").read_text()))
    rows, missing = [], []
    for cfg in runs:
        f = Path(results) / run_id(cfg) / "final.parquet"
        if not f.exists():
            missing.append(run_id(cfg))
            continue
        r = pd.read_parquet(f).iloc[0].to_dict()
        r.update({"tuning_config": cfg["tuning_config"], "arm": cfg["arm"], "task": task_label(cfg["task"]),
                  "kind": "regression"})
        rows.append(r)
    df = pd.DataFrame(rows)
    print(f"{len(df)} of {len(runs)} a4_noread tuning runs found")
    if missing:
        print(f"{len(missing)} runs missing, e.g.:\n  " + "\n  ".join(missing[:20]))
        if not allow_partial:
            raise SystemExit("incomplete tuning: a4_noread_tuned.yaml NOT written (finish the runs, "
                             "or use --allow-partial to only look at the ranking)")
    if df.empty:
        print("no results yet: nothing to rank")
        return
    ranks = rank_configs(df)
    best = ranks.groupby("arm").head(1)
    print(ranks.to_string(index=False))
    print("\nchosen:\n" + best.to_string(index=False))
    if missing:
        print("\n--allow-partial: nothing written")
        return
    row = next(best.itertuples())
    chosen = {NOREAD: {"tuning_config": int(row.tuning_config), "mean_rank": float(row.mean_rank),
                       "arm_params": configurations()[int(row.tuning_config)]}}
    (OUT / "a4_noread_tuned.yaml").write_text(
        "# Chosen configuration of a4_noread (scripts/make_weather_stage0.py tuned).\n"
        + yaml.safe_dump(chosen, sort_keys=True))
    REPORT.mkdir(parents=True, exist_ok=True)
    ranks.to_csv(REPORT / "tuning_ranks.csv", index=False)
    print(f"-> {OUT / 'a4_noread_tuned.yaml'}, {REPORT / 'tuning_ranks.csv'}")


# ------------------------------------------------------------------ configs --
def arm_params(noread_tuned: dict) -> dict:
    """Each Stage 0 arm's settings: A1 and A4 as screened, trees_ro as run in
    the readout controls, a4_noread as tuned here."""
    t = yaml.safe_load((WP2 / "tuned.yaml").read_text())
    ro = yaml.safe_load((WP2 / "readout_tuned.yaml").read_text())
    if NOREAD not in (noread_tuned or {}):
        raise SystemExit("no tuned configuration for a4_noread: run the tuning first")
    return {"a1": t["a1"]["arm_params"], "a4": t["a4"]["arm_params"],
            "trees_ro": ro["trees_ro"]["arm_params"], NOREAD: noread_tuned[NOREAD]["arm_params"]}


def isolation_batch(params: dict) -> dict:
    cases = [{"arm": a, "arm_params": params[a]} for a in ISO_ARMS]
    return {"base": {"pop_size": "auto", "max_generations": 10 ** 9, "checkpoint_every": 25},
            "cases": cases, "grid": {"budget": BUDGETS, "task": isolation_tasks()}, "seeds": SEEDS}


def isolation_k20_batch(params: dict) -> dict | None:
    """a4_noread at k = 20, if its tuned k is not 20 (descriptive)."""
    p = params[NOREAD]
    if p.get("n_trees", 20) == 20:
        return None
    return {"base": {"pop_size": "auto", "max_generations": 10 ** 9, "checkpoint_every": 25},
            "cases": [{"arm": NOREAD, "arm_params": {**p, "n_trees": 20}}],
            "grid": {"budget": BUDGETS, "task": isolation_tasks()}, "seeds": SEEDS}


def n_train(name: str) -> int:
    """Training cases of the set's SRBench split (independent of the seed:
    the split sizes depend only on the number of rows)."""
    from lmgp.bench.srbench import srbench_task
    from lmgp.core.rng import seed_for

    sizes = {srbench_task(name, split_seed=seed_for(s)).n_train for s in SEEDS[:2]}
    assert len(sizes) == 1, (name, sizes)
    return sizes.pop()


def public_budget(n: int) -> float:
    return PER_CASE * n


def public_batch(params: dict, n_trains: dict) -> dict:
    cases = [{"arm": a, "arm_params": params[a], "task": {"kind": "srbench", "name": s},
              "budget": public_budget(n_trains[s])} for a in PUB_ARMS for s in SETS]
    return {"base": {"pop_size": PUB_POP, "max_generations": 10 ** 9, "checkpoint_every": 25},
            "cases": cases, "seeds": SEEDS}


def write():
    OUT.mkdir(parents=True, exist_ok=True)
    nt = OUT / "a4_noread_tuned.yaml"
    params = arm_params(yaml.safe_load(nt.read_text()) if nt.exists() else None)
    iso = isolation_batch(params)
    (OUT / "stage0_isolation.yaml").write_text(
        "# Stage 0a isolation (docs/weather-a4-plan.md), generated by scripts/make_weather_stage0.py.\n"
        "# 3 arms x 2 budgets x 48 tasks (instance 1) x 10 seeds (indices 10-19); elements of 10 runs:\n"
        "# 1-96 a4, 97-192 a4_noread, 193-288 trees_ro, 1e9 before 1e10 within each.\n"
        + yaml.safe_dump(iso, sort_keys=False))
    print(f"{len(expand_batch(iso))} runs -> {OUT / 'stage0_isolation.yaml'}")
    k20 = isolation_k20_batch(params)
    f20 = OUT / "stage0_isolation_k20.yaml"
    if k20 is None:
        if f20.exists():
            f20.unlink()
        print("a4_noread's tuned k is 20: no k = 20 batch")
    else:
        f20.write_text(
            "# Stage 0a, descriptive: a4_noread at k = 20 (its tuned k is not 20). 2 budgets x 48 tasks x\n"
            "# 10 seeds; elements of 10 runs, 1e9 before 1e10.\n" + yaml.safe_dump(k20, sort_keys=False))
        print(f"{len(expand_batch(k20))} runs -> {f20}")
    n_trains = {s: n_train(s) for s in SETS}
    pub = public_batch(params, n_trains)
    (OUT / "stage0_public.yaml").write_text(
        "# Stage 0b public benchmarks (docs/weather-a4-plan.md), generated by scripts/make_weather_stage0.py.\n"
        "# 4 arms x 12 PMLB sets x 10 seeds (indices 10-19, the split seeds); budget 1e10/256 units per\n"
        "# training case, population 1000. One run per element: 1-120 a1, 121-240 trees_ro,\n"
        "# 241-360 a4_noread, 361-480 a4; sets in the plan's order, seeds within a set.\n"
        "# Training cases per set: " + json.dumps(n_trains) + "\n"
        + yaml.safe_dump(pub, sort_keys=False))
    print(f"{len(expand_batch(pub))} runs -> {OUT / 'stage0_public.yaml'}")


def fetch():
    from lmgp.bench.srbench import load_xy

    for s in SETS:
        X, y = load_xy(s)
        print(f"{s}: {X.shape[0]} rows, {X.shape[1]} features")


# ---------------------------------------------------------------- baselines --
RIDGE_ALPHAS = [10.0 ** k for k in range(-6, 5)]
LGBM_TREES = [50, 100, 250, 500, 1000]
LGBM_LR = [0.01, 0.05, 0.1]
LGBM_LEAVES = [15, 31]


def ridge_fit(X, y, alpha):
    """Ridge on standardised inputs with an unpenalised intercept."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ w + ym


def baseline_rows(task, seed: int) -> list[dict]:
    """Ridge (alpha chosen on validation) and LightGBM (setting chosen on
    validation) fitted on the training split, scored on test."""
    from lmgp.run.runner import mse, r2

    rows = []
    best = None
    for a in RIDGE_ALPHAS:
        f = ridge_fit(task.X_train, task.y_train, a)
        v = mse(f(task.X_val), task.y_val)
        if best is None or v < best[0]:
            best = (v, a, f)
    v, a, f = best
    te = f(task.X_test)
    rows.append({"model": "ridge", "val_mse": v, "test_mse": mse(te, task.y_test), "test_r2": r2(te, task.y_test),
                 "setting": json.dumps({"alpha": a})})
    import lightgbm as lgb

    best = None
    for lr in LGBM_LR:
        for leaves in LGBM_LEAVES:
            # LightGBM's own API (its scikit-learn wrapper would need scikit-learn); other settings default
            params = {"objective": "regression", "learning_rate": lr, "num_leaves": leaves,
                      "seed": seed % (2 ** 31), "num_threads": 1, "deterministic": True,
                      "force_row_wise": True, "verbose": -1}
            m = lgb.train(params, lgb.Dataset(task.X_train, task.y_train), num_boost_round=max(LGBM_TREES))
            for n in LGBM_TREES:
                v = mse(m.predict(task.X_val, num_iteration=n), task.y_val)
                if best is None or v < best[0]:
                    best = (v, {"n_estimators": n, "learning_rate": lr, "num_leaves": leaves}, m)
    v, s, m = best
    te = m.predict(task.X_test, num_iteration=s["n_estimators"])
    rows.append({"model": "lightgbm", "val_mse": v, "test_mse": mse(te, task.y_test),
                 "test_r2": r2(te, task.y_test), "setting": json.dumps(s)})
    return rows


def baselines(out=BASELINES, sets=SETS, seeds=SEEDS):
    from lmgp.bench.srbench import srbench_task
    from lmgp.core.rng import seed_for

    rows = []
    for s in sets:
        for i in seeds:
            seed = seed_for(i)
            task = srbench_task(s, split_seed=seed)
            for r in baseline_rows(task, seed):
                rows.append({"dataset": s, "seed_index": i, "split_seed": seed, "n_train": task.n_train, **r})
        print(f"{s}: done", flush=True)
    df = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} rows -> {out}")
    return df


# --------------------------------------------------------------------- rules --
def r0a(df: pd.DataFrame, alpha=0.05):
    """R0a on one row per run (arm, task, budget, err). Returns (table, n, wins)."""
    planned = [task_label(t) for t in isolation_tasks()]
    table, wins = rule_table(df, "a4", NOREAD, BUDGETS, planned, alpha)
    n = sum(wins[t] >= 1 for t in planned)
    return table, n, wins


def r0a_carried(n: int) -> str:
    return "a4" if n >= R0A_THRESHOLD else NOREAD


def r0b(df: pd.DataFrame, base: pd.DataFrame, arm: str, alpha=0.05):
    """R0b for `arm` against A1 and ridge. `df`: one row per GP run (arm,
    task = set name, err = test MSE, r2 = test R2); `base`: the baselines
    table (dataset, model, test_r2). Returns (table, wins, losses, n_ridge, pass)."""
    d = df.assign(budget=PUB_BUDGET_LABEL)
    table, w = rule_table(d, arm, "a1", [PUB_BUDGET_LABEL], SETS, alpha)
    table = table.set_index("task")
    rid = base[base.model == "ridge"].groupby("dataset").test_r2.median()
    med = d[d.arm == arm].groupby("task").r2.median()
    table["median_r2"] = [med.get(s, np.nan) for s in table.index]
    table["ridge_median_r2"] = [rid.get(s, np.nan) for s in table.index]
    table["above_ridge"] = table["median_r2"] > table["ridge_median_r2"]
    wins = int(sum(w[s] >= 1 for s in SETS))
    losses = int(table["a1_beats"].sum())
    n_ridge = int(table["above_ridge"].sum())
    ok = r0b_pass(wins, losses, n_ridge)
    return table.reset_index(), wins, losses, n_ridge, ok


def r0b_pass(wins: int, losses: int, n_ridge: int) -> bool:
    return wins >= R0B_WINS and losses <= R0B_MAX_LOSSES and n_ridge >= R0B_RIDGE


def _collect(batch: dict, results, arms=None):
    rows, missing = [], []
    for cfg in expand_batch(batch):
        if arms and cfg["arm"] not in arms:
            continue
        f = Path(results) / run_id(cfg) / "final.parquet"
        if not f.exists():
            missing.append(run_id(cfg))
            continue
        r = pd.read_parquet(f).iloc[0]
        task = cfg["task"]["name"] if cfg["task"]["kind"] == "srbench" else task_label(cfg["task"])
        rows.append({"arm": cfg["arm"], "task": task, "budget": cfg["budget"], "err": run_score(r, cfg),
                     "r2": float(r["test_r2"])})
    return pd.DataFrame(rows, columns=["arm", "task", "budget", "err", "r2"]), missing


def _published():
    if not PUBLISHED.exists():
        return None
    pub = pd.read_feather(PUBLISHED)
    pub = pub[pub.dataset.isin(SETS) & pub.algorithm.isin(PUBLISHED_ALGS)]
    return pub.pivot_table(index="dataset", columns="algorithm", values="r2_test", aggfunc="median")


def test(results: str, public: str, baselines_csv=BASELINES, alpha=0.05, allow_partial=False):
    fmt = lambda v: f"{v:.3g}"  # noqa: E731
    # ---- R0a
    iso = yaml.safe_load((OUT / "stage0_isolation.yaml").read_text())
    df, missing = _collect(iso, results)
    if missing:
        print(f"0a: {len(missing)} planned runs missing, e.g.:\n  " + "\n  ".join(missing[:20]))
        if not allow_partial:
            raise SystemExit("incomplete 0a runs: no verdict (use --allow-partial to look anyway)")
    table, n, _ = r0a(df, alpha)
    print("== R0a: A4 against a4_noread (48 synthetic tasks, instance 1) ==")
    print(table.to_string(index=False, float_format=fmt))
    n_rev = int(table.groupby("task")[f"{NOREAD}_beats"].any().sum())
    a0 = "INCOMPLETE" if missing else None
    carried = None if missing else r0a_carried(n)
    print(f"\nReverse direction (reported only): a4_noread beats A4 at >= 1 budget on {n_rev} of 48 tasks.")
    print(f"A4 beats a4_noread at >= 1 budget on {n} of 48 planned tasks; needs {R0A_THRESHOLD} -> "
          + (a0 or f"carried arm: {carried}" + (" (reads credited)" if carried == "a4" else
                                                 " (many shallow trees under a readout)")))
    # descriptive: a4_noread against trees_ro
    t2, w2 = rule_table(df, NOREAD, "trees_ro", BUDGETS, [task_label(t) for t in isolation_tasks()], alpha)
    print(f"Descriptive: a4_noread beats trees_ro on {sum(v >= 1 for v in w2.values())} of 48, "
          f"trees_ro beats a4_noread on {int(t2.groupby('task')['trees_ro_beats'].any().sum())}.")

    # ---- R0b
    pubb = yaml.safe_load((OUT / "stage0_public.yaml").read_text())
    pdf, pmissing = _collect(pubb, public)
    bmissing = []
    if Path(baselines_csv).exists():
        base = pd.read_csv(baselines_csv)
        have = set(zip(base[base.model == "ridge"].dataset, base[base.model == "ridge"].seed_index))
        bmissing = [(s, i) for s in SETS for i in SEEDS if (s, i) not in have]
    else:
        base = pd.DataFrame(columns=["dataset", "seed_index", "model", "test_r2"])
        bmissing = [(s, i) for s in SETS for i in SEEDS]
    if pmissing or bmissing:
        print(f"\n0b: {len(pmissing)} planned GP runs and {len(bmissing)} ridge fits missing, e.g.:\n  "
              + "\n  ".join(pmissing[:20]))
        if not allow_partial:
            raise SystemExit("incomplete 0b: no verdict (use --allow-partial to look anyway)")
    pub = _published()
    verdict = None
    for arm in ([carried] if carried else ["a4", NOREAD]):
        tb, wins, losses, n_ridge, ok = r0b(pdf, base, arm, alpha)
        print(f"\n== R0b: {arm} against A1 and ridge (12 PMLB sets) ==")
        print(tb.drop(columns=["budget", "p_holm", "p_rev_holm"]).to_string(index=False, float_format=fmt))
        print(f"{arm}: beats A1 on {wins} of 12 (needs {R0B_WINS}), loses on {losses} (at most {R0B_MAX_LOSSES}); "
              f"median test R2 above ridge on {n_ridge} of 12 (needs {R0B_RIDGE})")
        if arm == carried:
            verdict = None if (pmissing or bmissing) else ok
    label = "INCOMPLETE" if verdict is None else ("PASS: Stage 1 may be planned (second yes needed)"
                                                  if verdict else "FAIL: Stage 1 is not run")
    print(f"\nR0b ({carried or 'carried arm unknown'}) -> {label}")

    # ---- descriptive: all arms and baselines, published medians
    if not pdf.empty or not base.empty:
        med = pdf.pivot_table(index="task", columns="arm", values="r2", aggfunc="median")
        bl = base.pivot_table(index="dataset", columns="model", values="test_r2", aggfunc="median")
        out = pd.DataFrame(index=SETS).join(med).join(bl)
        if pub is not None:
            out = out.join(pub.add_prefix("SRBench_"))
        print("\nMedian test R2 (ours: 10 splits, seed indices 10-19; SRBench: published, different splits and"
              " budgets, no rule):")
        print(out.to_string(float_format=lambda v: f"{v:.3f}"))
    return carried, verdict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tuning", "tuned", "fetch", "write", "baselines", "test"])
    ap.add_argument("--results", default=None)
    ap.add_argument("--public", default="results/stage0_public")
    ap.add_argument("--baselines", default=str(BASELINES))
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    if a.mode == "tuning":
        write_tuning()
    elif a.mode == "tuned":
        tuned(a.results or "results/stage0_tuning", a.allow_partial)
    elif a.mode == "fetch":
        fetch()
    elif a.mode == "write":
        write()
    elif a.mode == "baselines":
        baselines(a.baselines)
    else:
        test(a.results or "results/stage0_isolation", a.public, a.baselines, allow_partial=a.allow_partial)
