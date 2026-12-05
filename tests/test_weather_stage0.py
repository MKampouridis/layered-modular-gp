"""Stage 0 of docs/weather-a4-plan.md: the arm `a4_noread`, its tuning, the
0a and 0b campaigns (configs, job numbering) and rules R0a and R0b."""
import dataclasses
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from lmgp.arms.a4_mmtgp import A4Config, make_a4
from lmgp.arms.a4_noread import A4NoReadConfig, make_a4_noread
from lmgp.core.graph import REF, GraphProgram, ReadoutGraph
from lmgp.core.primitives import parity_set, regression_set
from lmgp.core.reference import reference_eval_graph
from lmgp.run.a4_noread_tuning import NOREAD_TUNING_TASKS, configurations, effective, tuning_batch
from lmgp.run.config import expand_batch, run_id, task_label
from lmgp.run.runner import Run, build_arm
from lmgp.run.tuning import configurations as a4_configurations

ROOT = Path(__file__).resolve().parents[1]
TASK = {"kind": "comp", "levels": 2, "reuse": 2, "noise": 0.01, "instance": 100}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = _script("make_weather_stage0")


def data(pset, n=23, seed=0):
    return np.random.default_rng(seed).uniform(-3, 3, size=(n, pset.n_vars))


def bred(arm, n=40, gens=5, seed=0):
    rng = np.random.default_rng(seed)
    pop = arm.init_population(n, rng)
    for _ in range(gens):
        pop = [arm.vary([pop[i], pop[(i + 7) % n]], rng) for i in range(n)]
    return pop


# ---- the arm: A4 without the reads ------------------------------------------------------------
def test_config_is_a4s_with_window_0_and_every_tree_reading_inputs():
    for k in (10, 14, 20, 24):
        nr = A4NoReadConfig(n_trees=k, p_macro=0.3, p_crossover=0.5, p_mutation=0.2)
        a4 = A4Config(n_trees=k, p_macro=0.3, p_crossover=0.5, p_mutation=0.2, window=k // 2, input_trees=k // 2)
        d_nr, d_a4 = dataclasses.asdict(nr.a4_config()), dataclasses.asdict(a4)
        assert d_nr["window"] == 0 and d_nr["input_trees"] == k
        assert {f for f in d_a4 if d_a4[f] != d_nr[f]} == {"window", "input_trees"}
    # every A4Config field except the two reads fields is an A4NoReadConfig field, with the same default
    a4f = {f.name: f.default for f in dataclasses.fields(A4Config) if f.name not in ("window", "input_trees")}
    nrf = {f.name: f.default for f in dataclasses.fields(A4NoReadConfig)}
    assert set(a4f) == set(nrf)
    assert all(a4f[k] == nrf[k] for k in a4f if k != "extra")


@pytest.mark.parametrize("k", [10, 14, 20])
def test_no_reads_between_trees_and_a4s_shape_and_charge(k):
    arm = make_a4_noread(regression_set(3), n_trees=k)
    X = data(arm.pset)
    for p in bred(arm):
        assert arm.is_valid(p) and isinstance(p, ReadoutGraph) and p.n_modules == k
        for x in range(k):
            assert all(a < 0 for c, a in zip(p.codes[x], p.args[x]) if c == REF)  # inputs only
        assert p.expanded_size() <= 500 and p.depth() <= 17
        # every tree once; cost = sum of tree sizes + the readout's 3(k - 1), as for A4
        assert p.cost_per_case() == sum(len(p.codes[x]) for x in range(k)) + 3 * (k - 1)
        F = p.evaluate(X)
        for x in range(k):
            q = GraphProgram(p.pset, p.levels, list(p.codes[:k]) + [[REF]], list(p.args[:k]) + [[x]])
            out, _ = reference_eval_graph(q, X)
            np.testing.assert_allclose(F[:, x], out, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_trees_keep_a4s_depth_limit_of_2():
    arm = make_a4_noread(regression_set(3))
    from lmgp.arms.hier import _body_depth

    for p in bred(arm, gens=8):
        assert max(_body_depth(p.codes[x], arm.ar) for x in range(20)) <= 2


def test_same_draws_as_a4_when_macro_crossover_is_off():
    """With p_macro = 0, a4_noread and A4's class given window 0 and every
    tree reading the inputs breed identical populations from the same seed:
    the arm is A4's code with the reads removed."""
    ps = regression_set(3)
    kw = dict(n_trees=14, p_macro=0.0, p_crossover=0.6, p_mutation=0.4)
    a = make_a4_noread(ps, **kw)
    b = make_a4(ps, window=0, input_trees=14, **kw)
    pa, pb = bred(a, gens=6, seed=3), bred(b, gens=6, seed=3)
    assert [p.key() for p in pa] == [p.key() for p in pb]


def test_macro_crossover_uses_a4s_blocks():
    """Macro crossover draws the partner's tree from A4's block of k // 2
    trees: the same child as A4's macro crossover with window k // 2."""
    ps = regression_set(3)
    for k in (10, 14, 20, 24):
        a = make_a4_noread(ps, n_trees=k)
        ref = make_a4(ps, n_trees=k, window=k // 2, input_trees=k)
        pop = bred(a, n=20, gens=2, seed=k)
        for i in range(20):
            r1, r2 = np.random.default_rng(i), np.random.default_rng(i)
            c1 = a.macro_crossover(pop[i], pop[(i + 3) % 20], r1)
            c2 = ref.macro_crossover(pop[i], pop[(i + 3) % 20], r2)
            assert c1.key() == c2.key()
            assert r1.integers(1 << 30) == r2.integers(1 << 30)


def test_describe_differs_from_a4_only_in_the_reads():
    t = yaml.safe_load((ROOT / "configs" / "wp2" / "tuned.yaml").read_text())["a4"]["arm_params"]
    ps = regression_set(5)
    da = make_a4(ps, A4Config(**t)).describe()
    nr = {k: v for k, v in t.items() if k not in ("window", "input_trees")}
    dn = make_a4_noread(ps, A4NoReadConfig(**nr)).describe()
    diff = {k for k in set(da) | set(dn) if da.get(k) != dn.get(k)}
    assert diff == {"arm", "window", "input_trees", "macro_block"}
    assert dn["window"] == 0 and dn["input_trees"] == 20 and dn["macro_block"] == t["window"] == 10


def test_boolean_output_is_last_tree():
    arm = make_a4_noread(parity_set(4), n_trees=10)
    for p in bred(arm, n=20, gens=2):
        assert not isinstance(p, ReadoutGraph) and list(p.codes[-1]) == [REF] and list(p.args[-1]) == [9]
        out, cnt = reference_eval_graph(p, data(p.pset).round() > 0)
        assert cnt == p.cost_per_case() * 23


def test_runner_builds_it_and_existing_arms_unchanged():
    ps = regression_set(5)
    from types import SimpleNamespace

    arm = build_arm("a4_noread", SimpleNamespace(pset=ps), {"n_trees": 14})
    assert arm.name == "a4_noread" and arm.a4.window == 0 and arm.a4.input_trees == 14
    with pytest.raises(ValueError):
        build_arm("a4_noread", SimpleNamespace(pset=ps), {"window": 3})  # not a parameter of this arm
    assert build_arm("a4", SimpleNamespace(pset=ps), {}).a4 == A4Config()


def test_run_deterministic_budget_exact_and_weights_recorded():
    cfg = {"arm": "a4_noread", "task": TASK, "arm_params": {"n_trees": 10}, "pop_size": 40,
           "max_generations": 10 ** 6, "budget": 1_500_000, "seed_index": 100}
    a, b = Run(dict(cfg)).execute(), Run(dict(cfg)).execute()
    for k in ("units", "evals", "generations", "best_train", "model", "test_mse", "readout_w"):
        assert a[k] == b[k], k
    assert a["units"] <= 1_500_000 and len(eval(a["readout_w"])) == 10
    assert Run({**cfg, "seed_index": 101}).execute()["model"] != a["model"]


# ---- tuning -------------------------------------------------------------------------------------
def test_tuning_configurations_are_a4s_without_the_reads():
    cs, a4 = configurations(), a4_configurations("a4")
    assert len(cs) == 20 and len({effective(p) for p in cs}) == 20
    assert cs[0] == {} and a4[0] == {}
    for c, d in zip(cs, a4):
        assert c == {k: v for k, v in d.items() if k not in ("window", "input_trees")}
        if c:
            assert c["n_trees"] in (10, 14, 20, 24) and abs(c["p_macro"] + c["p_crossover"] + c["p_mutation"] - 1) < 0.01
    # A4's screened setting is among them (configuration 4)
    t = yaml.safe_load((ROOT / "configs" / "wp2" / "tuned.yaml").read_text())["a4"]
    assert a4[t["tuning_config"]] == t["arm_params"]


def test_tuning_batch_300_runs_and_numbering():
    runs = expand_batch(tuning_batch())
    assert len(runs) == 300 and len({run_id(r) for r in runs}) == 300
    assert {task_label(t) for t in NOREAD_TUNING_TASKS} == {
        "comp_L2_R2_n0.01_i100", "comp_L3_R3_n0.01_i101", "comp_L4_R2_n0.01_i102"}
    assert {r["seed_index"] for r in runs} == {100, 101, 102, 103, 104}
    assert all(r["budget"] == 1e10 and r["arm"] == "a4_noread" and r["pop_size"] == "auto" for r in runs)
    for e in range(1, 61):  # elements of 5 runs: one configuration and task
        el = runs[(e - 1) * 5: e * 5]
        assert len({(r["tuning_config"], task_label(r["task"])) for r in el}) == 1
        assert el[0]["tuning_config"] == (e - 1) // 3


def test_committed_tuning_config_is_regenerated_identically(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "OUT", tmp_path)
    M.write_tuning()
    assert (tmp_path / "stage0_tuning.yaml").read_bytes() == \
        (ROOT / "configs" / "weather" / "stage0_tuning.yaml").read_bytes()


def test_tuned_refuses_incomplete_results(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "OUT", tmp_path)
    monkeypatch.setattr(M, "REPORT", tmp_path / "rep")
    (tmp_path / "stage0_tuning.yaml").write_text(yaml.safe_dump(tuning_batch()))
    with pytest.raises(SystemExit, match="incomplete"):
        M.tuned(str(tmp_path / "none"))
    M.tuned(str(tmp_path / "none"), allow_partial=True)
    assert not (tmp_path / "a4_noread_tuned.yaml").exists() and not (tmp_path / "rep").exists()


# ---- campaigns ----------------------------------------------------------------------------------
def fake_tuned(i):
    return {"a4_noread": {"tuning_config": i, "mean_rank": 1.0, "arm_params": configurations()[i]}}


NT = {s: 100 + 10 * j for j, s in enumerate(M.SETS)}  # stand-in training sizes


def test_isolation_2880_runs_numbering_and_fresh_tasks():
    params = M.arm_params(fake_tuned(4))
    runs = expand_batch(M.isolation_batch(params))
    assert len(runs) == 2880 and len({run_id(r) for r in runs}) == 2880
    tasks = {task_label(r["task"]) for r in runs}
    assert len(tasks) == 48 and all(t.startswith("comp_") and t.endswith("_i1") for t in tasks)
    assert {r["seed_index"] for r in runs} == set(range(10, 20))
    assert {r["budget"] for r in runs} == {1e9, 1e10}
    order = ["a4", "a4_noread", "trees_ro"]
    for e in range(1, 289):  # elements of 10 runs: one arm, budget and task
        el = runs[(e - 1) * 10: e * 10]
        assert len({(r["arm"], r["budget"], task_label(r["task"])) for r in el}) == 1
        assert el[0]["arm"] == order[(e - 1) // 96]
        assert el[0]["budget"] == (1e9 if (e - 1) % 96 < 48 else 1e10)
    # no run or task seen before: not the screening, readout or tuning tasks; seeds 0-9 unused
    old = set()
    for f in ("wp2-screening", "wp2-readout-controls"):
        old |= set(pd.read_csv(ROOT / "reports" / f / "final_runs.csv.gz", usecols=["run_id"]).run_id)
    assert not {run_id(r) for r in runs} & old
    assert not any(t.endswith("_i1") for t in {i.split("__")[1] for i in old})


def test_arms_keep_their_settings_as_run_before():
    """A4 and trees_ro carry exactly the settings they were run with: on
    instance 0 with seeds 0-9 the same cases give the screening's and the
    readout controls' run ids."""
    params = M.arm_params(fake_tuned(4))
    batch = M.isolation_batch(params)
    batch["grid"]["task"] = [{**t, "instance": 0} for t in batch["grid"]["task"]]
    batch["seeds"] = 10
    ids = {r["arm"]: set() for r in expand_batch(batch)}
    for r in expand_batch(batch):
        ids[r["arm"]].add(run_id(r))
    scr = pd.read_csv(ROOT / "reports" / "wp2-screening" / "final_runs.csv.gz", usecols=["run_id", "arm", "budget"])
    ro = pd.read_csv(ROOT / "reports" / "wp2-readout-controls" / "final_runs.csv.gz", usecols=["run_id", "arm"])
    assert ids["a4"] == set(scr[(scr.arm == "a4") & scr.budget.isin([1e9, 1e10])
                                & scr.run_id.str.contains("comp_")].run_id)
    assert ids["trees_ro"] == set(ro[ro.arm == "trees_ro"].run_id)
    # A1 in 0b: the screened setting
    t = yaml.safe_load((ROOT / "configs" / "wp2" / "tuned.yaml").read_text())
    assert params["a1"] == t["a1"]["arm_params"] and params["a4"] == t["a4"]["arm_params"]


def test_k20_batch_only_when_tuned_k_is_not_20():
    assert M.isolation_k20_batch(M.arm_params(fake_tuned(4))) is None  # k = 20
    assert M.isolation_k20_batch(M.arm_params(fake_tuned(0))) is None  # default, k = 20
    p = M.arm_params(fake_tuned(2))
    assert p["a4_noread"]["n_trees"] == 14
    runs = expand_batch(M.isolation_k20_batch(p))
    assert len(runs) == 960 and len({run_id(r) for r in runs}) == 960
    assert all(r["arm"] == "a4_noread" and r["arm_params"]["n_trees"] == 20 for r in runs)
    assert all(r["arm_params"]["p_macro"] == p["a4_noread"]["p_macro"] for r in runs)
    iso = {run_id(r) for r in expand_batch(M.isolation_batch(p))}
    assert not {run_id(r) for r in runs} & iso


def test_arm_params_need_the_tuning():
    with pytest.raises(SystemExit):
        M.arm_params(None)


def test_public_480_runs_numbering_and_per_case_budget():
    params = M.arm_params(fake_tuned(2))
    runs = expand_batch(M.public_batch(params, NT))
    assert len(runs) == 480 and len({run_id(r) for r in runs}) == 480
    assert len(M.SETS) == 12 == len(set(M.SETS))
    assert set(M.SETS[:5]) == {"1027_ESL", "227_cpu_small", "230_machine_cpu", "556_analcatdata_apnea2", "561_cpu"}
    pub = pd.read_feather(ROOT / "data" / "srbench" / "black-box_results.feather") \
        if (ROOT / "data" / "srbench" / "black-box_results.feather").exists() else None
    if pub is not None:
        assert set(M.SETS) <= set(pub.dataset)
    order = ["a1", "trees_ro", "a4_noread", "a4"]
    for i, r in enumerate(runs):  # one run per element
        a, s, seed = divmod(i, 120)[0], divmod(i % 120, 10)[0], i % 10
        assert r["arm"] == order[a] and r["task"] == {"kind": "srbench", "name": M.SETS[s]}
        assert r["seed_index"] == 10 + seed and r["arm_params"] == params[order[a]]
        assert r["budget"] == pytest.approx(3.90625e7 * NT[M.SETS[s]]) and r["pop_size"] == 1000
    assert M.public_budget(256) == 1e10


def test_existing_configs_unchanged():
    wp2 = ROOT / "configs" / "wp2"
    md5 = {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in sorted(wp2.glob("*.yaml"))}
    # checksums at the parent commit (21f6f17)
    assert md5 == {"readout_controls.yaml": "3dc4ee2861b30c39c8adef397cd3fd31",
                   "readout_tuned.yaml": "ed9225973a24c5f708e88bff34da621b",
                   "readout_tuning.yaml": "d0e404827b07443c02eeb57194f70cfe",
                   "screening.yaml": "8ddaeba0b9e058e8f1ba9b3633bcdab5",
                   "tuned.yaml": "f3e300763223a5a3bfdb057b44f2f37e",
                   "tuning.yaml": "8b206b765313e6fd48291f78d27a60a0"}


# ---- rules --------------------------------------------------------------------------------------
PLANNED = [task_label(t) for t in M.isolation_tasks()]


def iso_df(n_win, budgets_win=(1e9, 1e10)):
    """A4 clearly better than a4_noread on the first n_win tasks (at the
    budgets given), identical on the rest; trees_ro identical to a4_noread."""
    rows = []
    for j, t in enumerate(PLANNED):
        for b in M.BUDGETS:
            for s in range(10):
                same = 1.0 + 0.01 * s
                good = j < n_win and b in budgets_win
                rows += [{"arm": "a4", "task": t, "budget": b, "err": (0.1 + 0.001 * s) if good else same},
                         {"arm": "a4_noread", "task": t, "budget": b, "err": same},
                         {"arm": "trees_ro", "task": t, "budget": b, "err": same}]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("n_win,carried", [(24, "a4"), (23, "a4_noread"), (48, "a4"), (0, "a4_noread")])
def test_r0a_boundary_at_24_of_48(n_win, carried):
    _, n, wins = M.r0a(iso_df(n_win))
    assert len(wins) == 48 and n == n_win and M.r0a_carried(n) == carried


def test_r0a_counts_a_win_at_either_budget():
    _, n, _ = M.r0a(iso_df(24, budgets_win=(1e10,)))
    assert n == 24 and M.r0a_carried(n) == "a4"


def test_r0a_needs_holm_adjusted_p():
    """A raw p between 0.025 and 0.05 at both budgets is not a win after Holm over two budgets."""
    from scipy.stats import mannwhitneyu

    y = np.arange(10, dtype=float)
    x = y.copy()
    x[:7] -= 5.5  # A4's median is lower
    p = mannwhitneyu(x, y, alternative="less").pvalue
    assert 0.025 < p < 0.05 and np.median(x) < np.median(y)
    rows = [{"arm": arm, "task": PLANNED[0], "budget": b, "err": v}
            for b in M.BUDGETS for arm, vals in (("a4", x), ("a4_noread", y)) for v in vals]
    table, n, _ = M.r0a(pd.DataFrame(rows))
    assert n == 0 and (table[table.task == PLANNED[0]].p_holm >= 0.05).all()
    # at one budget only (the other clearly not better), Holm gives min(2p, ...) > 0.05 for p > 0.025
    rows = [r for r in rows if r["budget"] == 1e9] + \
        [{"arm": arm, "task": PLANNED[0], "budget": 1e10, "err": v} for arm in ("a4", "a4_noread") for v in y]
    assert M.r0a(pd.DataFrame(rows))[1] == 0


def pub_df(wins, losses, above_ridge, arm="a4"):
    """`arm` clearly better than A1 on the first `wins` sets, clearly worse on
    the next `losses`, the same on the rest; its median test R2 is 0.9 on the
    first `above_ridge` sets and 0.5 elsewhere, ridge's 0.7 everywhere."""
    rows, base = [], []
    for j, s in enumerate(M.SETS):
        for i in range(10):
            same = 1.0 + 0.01 * i
            e = (0.1 + 0.001 * i) if j < wins else (5.0 + 0.01 * i) if j < wins + losses else same
            r2 = (0.9 if j < above_ridge else 0.5) + 0.001 * i
            rows += [{"arm": arm, "task": s, "budget": 1.0, "err": e, "r2": r2},
                     {"arm": "a1", "task": s, "budget": 1.0, "err": same, "r2": 0.6}]
            base.append({"dataset": s, "seed_index": 10 + i, "model": "ridge", "test_r2": 0.7 + 0.001 * i})
    return pd.DataFrame(rows), pd.DataFrame(base)


@pytest.mark.parametrize("wins,losses,ridge,ok", [
    (6, 0, 12, True), (5, 0, 12, False),        # (i) at least 6 of 12 wins
    (6, 2, 12, True), (6, 3, 12, False),        # (i) at most 2 losses
    (12, 0, 9, True), (12, 0, 8, False),        # (ii) above ridge on at least 9 of 12
    (6, 2, 9, True), (9, 3, 9, False),
])
def test_r0b_boundaries(wins, losses, ridge, ok):
    df, base = pub_df(wins, losses, ridge)
    table, w, l, n_r, res = M.r0b(df, base, "a4")
    assert (w, l, n_r, res) == (wins, losses, ridge, ok)
    assert list(table.task) == M.SETS
    assert M.r0b_pass(wins, losses, ridge) == ok


def test_r0b_ridge_needs_a_strictly_higher_median():
    df, base = pub_df(12, 0, 0)
    df.loc[df.arm == "a4", "r2"] = 0.7 + 0.001 * np.tile(np.arange(10), 12)  # equal medians
    assert M.r0b(df, base, "a4")[3] == 0


# ---- the whole rule from files (INCOMPLETE on anything missing) ---------------------------------
def _fake_campaign(tmp_path, monkeypatch, a4_better=True, drop_iso=0, drop_pub=0, drop_ridge=0):
    out = tmp_path / "weather"
    out.mkdir()
    params = M.arm_params(fake_tuned(4))
    (out / "stage0_isolation.yaml").write_text(yaml.safe_dump(M.isolation_batch(params)))
    (out / "stage0_public.yaml").write_text(yaml.safe_dump(M.public_batch(params, NT)))
    monkeypatch.setattr(M, "OUT", out)
    monkeypatch.setattr(M, "PUBLISHED", tmp_path / "none.feather")
    res, pub = tmp_path / "iso", tmp_path / "pub"
    iso_runs = expand_batch(yaml.safe_load((out / "stage0_isolation.yaml").read_text()))
    pub_runs = expand_batch(yaml.safe_load((out / "stage0_public.yaml").read_text()))
    for runs, root, drop in ((iso_runs, res, drop_iso), (pub_runs, pub, drop_pub)):
        for c in runs[: len(runs) - drop]:
            d = root / run_id(c)
            d.mkdir(parents=True)
            good = c["arm"] in (("a4",) if a4_better else ("a4_noread",))
            pd.DataFrame([{"test_mse": (0.1 if good else 1.0) + 0.001 * c["seed_index"],
                           "test_r2": (0.95 if good else 0.5) + 0.001 * c["seed_index"]}]).to_parquet(
                d / "final.parquet")
    base = pd.DataFrame([{"dataset": s, "seed_index": i, "model": "ridge", "test_r2": 0.7}
                         for s in M.SETS for i in M.SEEDS])
    base = base.iloc[: len(base) - drop_ridge]
    base.to_csv(tmp_path / "bl.csv", index=False)
    return str(res), str(pub), str(tmp_path / "bl.csv")


def test_rule_from_files_a4_carried_and_r0b_passes(tmp_path, monkeypatch, capsys):
    res, pub, bl = _fake_campaign(tmp_path, monkeypatch)
    carried, verdict = M.test(res, pub, bl)
    assert carried == "a4" and verdict is True
    o = capsys.readouterr().out
    assert "on 48 of 48 planned tasks" in o and "PASS" in o


def test_rule_from_files_noread_carried_and_r0b_judged_on_it(tmp_path, monkeypatch, capsys):
    res, pub, bl = _fake_campaign(tmp_path, monkeypatch, a4_better=False)
    carried, verdict = M.test(res, pub, bl)
    assert carried == "a4_noread" and verdict is True  # a4_noread beats A1 everywhere in the fake


@pytest.mark.parametrize("what", ["drop_iso", "drop_pub", "drop_ridge"])
def test_rule_incomplete_on_anything_missing(tmp_path, monkeypatch, capsys, what):
    res, pub, bl = _fake_campaign(tmp_path, monkeypatch, **{what: 1})
    with pytest.raises(SystemExit, match="incomplete"):
        M.test(res, pub, bl)
    carried, verdict = M.test(res, pub, bl, allow_partial=True)
    assert verdict is None and "INCOMPLETE" in capsys.readouterr().out
    if what == "drop_iso":
        assert carried is None


# ---- baselines ----------------------------------------------------------------------------------
def test_ridge_recovers_a_linear_target():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)) * [1, 10, 100, 0.1]
    y = X @ [1.0, -0.2, 0.03, 5.0] + 2.0
    f = M.ridge_fit(X, y, 1e-6)
    np.testing.assert_allclose(f(X), y, atol=1e-5)


def test_baselines_deterministic_on_a_cached_set():
    if not (ROOT / "data" / "pmlb" / "230_machine_cpu").exists():
        pytest.skip("PMLB set not cached")
    pytest.importorskip("lightgbm")
    a = M.baselines(Path("/dev/null"), sets=["230_machine_cpu"], seeds=[10])
    b = M.baselines(Path("/dev/null"), sets=["230_machine_cpu"], seeds=[10])
    assert list(a.model) == ["ridge", "lightgbm"]
    pd.testing.assert_frame_equal(a, b)
