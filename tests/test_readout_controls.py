"""Readout controls (docs/readout-controls-plan.md): the program class
`FeatureReadoutGraph`, the arms `trees_ro` and `a5_ro`, their tuning and the
campaign (configs, job numbering, the rule)."""
import hashlib
import importlib.util
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from lmgp.arms.readout_controls import A5ROConfig, TreesROConfig, make_a5_ro, make_trees_ro
from lmgp.core.graph import ERC, REF, FeatureReadoutGraph, GraphProgram, ReadoutGraph, input_ref
from lmgp.core.primitives import parity_set, regression_set
from lmgp.core.program import Architecture, TreeProgram
from lmgp.core.reference import reference_eval, reference_eval_graph
from lmgp.core.scaling import linear_readout
from lmgp.run.config import expand_batch, run_id, task_label
from lmgp.run.readout_tuning import (ARMS, K_VALUES, READOUT_TUNING_TASKS, config0, configurations,
                                     effective, tuning_batch)
from lmgp.run.runner import Run, build_arm

ROOT = Path(__file__).resolve().parents[1]
CAP = dict(max_size=500, max_depth=17)


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make(name, k, **kw):
    ps = regression_set(3)
    if name == "trees_ro":
        return make_trees_ro(ps, TreesROConfig(n_trees=k, **{"init_depth": (1, 3), **kw}))
    return make_a5_ro(ps, A5ROConfig(n_trees=k, **{"init_depth": (0, 2), **kw}))


ARMS_K = [(n, k) for n in ("trees_ro", "a5_ro") for k in (1, 4, 12)]


@pytest.fixture(params=ARMS_K, ids=[f"{n}-k{k}" for n, k in ARMS_K])
def rarm(request):
    return make(*request.param)


def data(pset, n=23, seed=0):
    return np.random.default_rng(seed).uniform(-3, 3, size=(n, pset.n_vars))


def bred(arm, n=50, gens=5, seed=0):
    rng = np.random.default_rng(seed)
    pop = arm.init_population(n, rng)
    for _ in range(gens):
        pop = [arm.vary([pop[i], pop[(i + 7) % n]], rng) for i in range(n)]
    return pop


def reference_count(p, X):
    """Slow reference: one case at a time, top-down from each feature tree,
    with one memo of module outputs per case shared by all k trees. Counts
    every node executed except module reads. Returns (outputs (n, k), count)."""
    fns = p.pset.functions
    count = [0]

    def run(b, row, memo):
        codes, args = p.codes[b], p.args[b]
        pos = [0]

        def node():
            i = pos[0]
            pos[0] += 1
            c = codes[i]
            if not (c == REF and args[i] >= 0):
                count[0] += 1
            if c == REF:
                a = args[i]
                if a < 0:
                    return row[-1 - a]
                if a not in memo:
                    memo[a] = run(a, row, memo)
                return memo[a]
            if c == ERC:
                return args[i]
            return fns[c].fn(*[node() for _ in range(fns[c].arity)])

        return node()

    out = []
    with np.errstate(all="ignore"):
        for r in range(X.shape[0]):
            memo = {}
            out.append([run(f, X[r], memo) for f in p.trees])
    return np.asarray(out, dtype=float), count[0]


def _inline(p, b):
    codes, args = [], []
    for c, a in zip(p.codes[b], p.args[b]):
        if c == REF and a >= 0:
            cc, aa = _inline(p, a)
            codes += cc
            args += aa
        else:
            codes.append(c)
            args.append(a)
    return codes, args


# ---- counter: hand examples ----------------------------------------------------------------
def _shared_module_program():
    # M0[L1] = mul(x0, x1); F0 = sin(M0); F1 = add(M0, x2)
    ps = regression_set(3)
    add, mul, sin = 0, 2, 4
    return FeatureReadoutGraph(ps, [1], [[mul, REF, REF], [sin, REF], [add, REF, REF]],
                               [[0, input_ref(0), input_ref(1)], [0, 0], [0, 0, input_ref(2)]])


def test_module_read_by_several_trees_charged_once():
    p = _shared_module_program()
    assert p.n_trees == 2 and p.readout_nodes == 3
    # module once (3) + sin (1) + add, x2 (2) + readout 3(k - 1) = 3
    assert p.cost_per_case() == 3 + 1 + 2 + 3
    X = data(p.pset, 10)
    _, cnt = reference_count(p, X)
    assert cnt == (p.cost_per_case() - p.readout_nodes) * 10
    # inlined: sin(mul(x0,x1)) (4) + add(mul(x0,x1), x2) (5) + 3
    assert p.expanded_size() == 4 + 5 + 3
    assert p.cost_per_case() <= p.expanded_size()


def test_zero_weight_columns_are_still_charged():
    ps = regression_set(2)
    add = 0
    # F0 = add(x0, x1); F1 = 0.5 (a constant: weight 0 in the fit)
    p = FeatureReadoutGraph(ps, [], [[add, REF, REF], [ERC]], [[0, input_ref(0), input_ref(1)], [0.5]])
    X = data(ps, 50)
    y = X[:, 0] + X[:, 1]
    a, w = linear_readout(p.evaluate(X), y)
    assert w[1] == 0.0
    assert p.cost_per_case() == 3 + 1 + 3 and p.expanded_size() == 3 + 1 + 3


def test_inactive_modules_cost_nothing():
    ps = regression_set(3)
    # M0 unread; M1 read by F0
    p = FeatureReadoutGraph(ps, [1, 1], [[2, REF, REF], [4, REF], [5, REF]],
                            [[0, input_ref(0), input_ref(1)], [0, input_ref(2)], [0, 1]])
    assert p.active == (False, True)
    assert p.cost_per_case() == 2 + 1 and p.stored_size() == 2 + 2 and p.expanded_size() == 3


# ---- counter: properties on bred programs -------------------------------------------------
def test_cost_and_outputs_match_reference(rarm):
    X = data(rarm.pset)
    for p in bred(rarm):
        out_ref, cnt = reference_count(p, X)
        assert cnt + 3 * (p.n_trees - 1) * X.shape[0] == p.cost_per_case() * X.shape[0]
        np.testing.assert_allclose(p.evaluate(X), out_ref, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_cost_at_most_expanded_size_and_identical_programs_cost_the_same(rarm):
    for p in bred(rarm, gens=3):
        assert p.cost_per_case() <= p.expanded_size()
        q = FeatureReadoutGraph(p.pset, list(p.levels), [list(c) for c in p.codes], [list(a) for a in p.args])
        assert q is not p and q == p and hash(q) == hash(p)
        assert q.cost_per_case() == p.cost_per_case() and q.expanded_size() == p.expanded_size()
        assert q.depth() == p.depth() and q.active_key == p.active_key


def test_expanded_size_and_depth_equal_explicit_inlining(rarm):
    for p in bred(rarm):
        k = p.n_trees
        trees = [_inline(p, f) for f in p.trees]
        assert p.expanded_size() == sum(len(c) for c, _ in trees) + 3 * (k - 1)
        # the same trees as A4's ReadoutGraph (no reads between them) give the same size and depth
        q = ReadoutGraph(p.pset, list(range(1, k + 1)), [c for c, _ in trees] + [[ERC]],
                         [a for _, a in trees] + [[0.0]])
        assert q.expanded_size() == p.expanded_size() and q.depth() == p.depth()


def test_trees_ro_is_a4_readout_without_reads_between_trees():
    """trees_ro programs cost, measure and evaluate exactly as A4's
    ReadoutGraph holding the same trees: the readout's charge is A4's."""
    arm = make("trees_ro", 8)
    X = data(arm.pset)
    for p in bred(arm):
        assert p.n_modules == 0
        q = ReadoutGraph(p.pset, list(range(1, 9)), list(p.codes) + [[ERC]], list(p.args) + [[0.0]])
        assert q.cost_per_case() == p.cost_per_case()
        assert q.expanded_size() == p.expanded_size() and q.depth() == p.depth()
        assert q.stored_size() == p.stored_size()
        np.testing.assert_array_equal(q.evaluate(X), p.evaluate(X))


def _to_tree(p, b):
    """A graph body with no module reads as an A1 TreeProgram."""
    arch = Architecture(p.pset)
    nf = len(p.pset.functions)
    codes, vals = [], []
    for c, a in zip(p.codes[b], p.args[b]):
        if c >= 0:
            codes.append(c)
            vals.append(0.0)
        elif c == REF:
            codes.append(nf + (-1 - a))
            vals.append(0.0)
        else:
            codes.append(arch.erc_code)
            vals.append(a)
    return TreeProgram(arch, [codes], [vals])


def test_k1_trees_ro_costs_what_the_same_a1_tree_costs():
    arm = make("trees_ro", 1)
    X = data(arm.pset)
    for p in bred(arm):
        t = _to_tree(p, p.out)
        assert t.cost_per_case() == p.cost_per_case() == reference_eval(t, X)[1] // X.shape[0]
        assert t.expanded_size() == p.expanded_size() and t.depth() == p.depth()
        np.testing.assert_allclose(p.evaluate(X)[:, 0], t.evaluate(X), equal_nan=True)


def test_k1_a5_ro_costs_what_the_same_a5_program_costs():
    arm = make("a5_ro", 1)
    X = data(arm.pset)
    for p in bred(arm):
        g = GraphProgram(p.pset, p.levels, p.codes, p.args, cached=True)
        assert g.cost_per_case() == p.cost_per_case() == reference_eval_graph(g, X)[1] // X.shape[0]
        assert g.expanded_size() == p.expanded_size() and g.depth() == p.depth()
        assert g.active == p.active
        np.testing.assert_allclose(p.evaluate(X)[:, 0], g.evaluate(X), equal_nan=True)


# ---- arms ---------------------------------------------------------------------------------
def test_offspring_valid_within_caps(rarm):
    for p in bred(rarm, n=60, gens=8, seed=3):
        assert rarm.is_valid(p) and p.is_well_formed()
        assert p.n_trees == rarm.k
        assert p.expanded_size() <= 500 and p.depth() <= 17


@pytest.mark.parametrize("name,ops", [("trees_ro", ["crossover", "mutate"]),
                                      ("a5_ro", ["crossover", "mutate", "rewire", "encapsulate", "delete"])])
def test_each_operator_valid_or_rejected(name, ops):
    arm = make(name, 4)
    rng = np.random.default_rng(5)
    pop = arm.init_population(40, rng)
    for op in ops:
        changed = 0
        for i in range(150):
            a, b = pop[i % 40], pop[(i * 7 + 1) % 40]
            child = arm.crossover(a, b, rng) if op == "crossover" else getattr(arm, op)(a, rng)
            assert isinstance(child, FeatureReadoutGraph) and child.is_well_formed() and child.n_trees == 4
            if arm.is_valid(child):
                changed += child != a
        assert changed > 20, op


def test_offspring_differ_from_parents_in_active_code():
    for name in ("trees_ro", "a5_ro"):
        arm = make(name, 4)
        rng = np.random.default_rng(4)
        pop = arm.init_population(40, rng)
        for _ in range(200):
            i, j = rng.integers(len(pop), size=2)
            c = arm.vary([pop[i], pop[j]], rng)
            if c is not pop[i]:
                assert c.active_key not in (pop[i].active_key, pop[j].active_key)


def test_trees_ro_has_no_reads_between_trees():
    arm = make("trees_ro", 12)
    for p in bred(arm, gens=8):
        assert p.n_modules == 0 and p.levels == ()
        for f in p.trees:
            assert all(a < 0 for c, a in zip(p.codes[f], p.args[f]) if c == REF)


def test_trees_ro_trees_capped_only_by_shared_caps():
    """No per-tree depth limit of 2 (A4's): trees grow deeper than 2."""
    arm = make("trees_ro", 4)
    deep = max(max(p._inlined[f][1] for f in p.trees) for p in bred(arm, gens=15))
    assert deep > 2
    assert arm.cfg.out_max_depth == arm.cfg.max_depth == 17


def test_a5_ro_strict_levels():
    arm = make("a5_ro", 8)
    L = arm.cfg.levels
    assert L == 4
    for p in bred(arm, gens=8):
        for b in range(len(p.codes)):
            lvl = p.levels[b] if b < p.n_modules else L + 1
            for c, a in zip(p.codes[b], p.args[b]):
                if c == REF:
                    if lvl == 1:
                        assert a < 0
                    else:
                        assert a >= 0 and p.levels[a] == lvl - 1


def test_a5_ro_library_is_a5s():
    """a5_ro's module settings are A5's (HierArmConfig) for the same params."""
    from lmgp.arms.hier import HierArmConfig, make_hier

    params = {"max_modules": 12, "module_max_depth": 4, "mutation_depth": 2, "p_crossover": 0.504,
              "p_delete": 0.057, "p_encapsulate": 0.087, "p_mutation": 0.3, "p_rewire": 0.052}
    a5 = make_hier("a5", regression_set(3), HierArmConfig(**params))
    ro = make_a5_ro(regression_set(3), A5ROConfig(**params))
    for f in ("levels", "connectivity", "cached", "min_modules", "max_modules", "init_modules",
              "module_init_depth", "module_max_depth", "out_max_depth", "mutation_depth", "p_crossover",
              "p_mutation", "p_rewire", "p_encapsulate", "p_delete", "p_internal", "max_size", "max_depth",
              "max_tries"):
        assert getattr(a5.cfg, f) == getattr(ro.cfg, f), f


def test_readout_arms_refuse_boolean_tasks():
    for name in ("trees_ro", "a5_ro"):
        with pytest.raises(ValueError, match="Boolean"):
            build_arm(name, SimpleNamespace(pset=parity_set(5)), {})


TASK = {"kind": "comp", "levels": 2, "reuse": 2, "noise": 0.01, "instance": 100}


@pytest.mark.parametrize("name", ["trees_ro", "a5_ro"])
def test_run_deterministic_budget_exact_and_weights_recorded(name):
    cfg = {"arm": name, "task": TASK, "arm_params": {"n_trees": 4}, "pop_size": 40,
           "max_generations": 10 ** 6, "budget": 1_500_000, "seed_index": 100}
    a, b = Run(dict(cfg)).execute(), Run(dict(cfg)).execute()
    for k in ("units", "evals", "generations", "best_train", "model", "test_mse", "readout_w"):
        assert a[k] == b[k], k
    assert a["units"] <= 1_500_000
    assert len(eval(a["readout_w"])) == 4
    c = Run({**cfg, "seed_index": 101}).execute()
    assert c["model"] != a["model"]


@pytest.mark.parametrize("name", ["trees_ro", "a5_ro"])
def test_checkpoint_resume_matches_uninterrupted(tmp_path, name):
    cfg = {"arm": name, "task": TASK, "arm_params": {"n_trees": 4}, "pop_size": 30,
           "max_generations": 6, "seed_index": 2, "checkpoint_every": 2}
    full = Run(cfg, tmp_path / "a").execute()
    r = Run({**cfg, "max_generations": 5}, tmp_path / "b")
    r._final = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        r.execute()
    ck = tmp_path / "b" / r.id / "ckpt.pkl"
    assert pickle.loads(ck.read_bytes())["gen"] == 4
    r2 = Run(cfg, tmp_path / "b")
    r2.id, r2.out = r.id, tmp_path / "b" / r.id
    resumed = r2.execute()
    for k in ("model", "units", "evals", "test_mse", "generations", "readout_w"):
        assert resumed[k] == full[k], k


# ---- tuning -------------------------------------------------------------------------------
def test_tuning_has_20_distinct_configurations_per_arm_within_ranges():
    for arm in ARMS:
        cs = configurations(arm)
        assert len(cs) == 20 and len({effective(arm, p) for p in cs}) == 20, arm
        for p in cs[1:]:
            assert p["n_trees"] in K_VALUES
            if arm == "trees_ro":
                assert 0.5 <= p["p_crossover"] <= 1 and 2 <= p["mutation_depth"] <= 5
                assert p["init_depth"][0] == 1 and p["init_depth"][1] in (2, 3, 4)
            else:
                assert p["max_modules"] in (4, 8, 12) and p["module_max_depth"] in (2, 3, 4)
                assert p["mutation_depth"] in (1, 2, 3)
                assert p["init_depth"][0] == 0 and p["init_depth"][1] in (1, 2)
                rates = [p[k] for k in ("p_crossover", "p_mutation", "p_rewire", "p_encapsulate", "p_delete")]
                assert abs(sum(rates) - 1) < 0.01


def test_configuration_0_is_the_parents_tuned_setting_with_k20():
    tuned = yaml.safe_load((ROOT / "configs" / "wp2" / "tuned.yaml").read_text())
    a1, a5 = tuned["a1"]["arm_params"], tuned["a5"]["arm_params"]
    t0, h0 = config0("trees_ro"), config0("a5_ro")
    assert t0["n_trees"] == h0["n_trees"] == tuned["a4"]["arm_params"]["n_trees"] == 20
    assert t0["p_crossover"] == a1["p_crossover"] and t0["mutation_depth"] == a1["mutation_depth"]
    assert all(h0[k] == v for k, v in a5.items())
    assert configurations("trees_ro")[0] == t0 and configurations("a5_ro")[0] == h0


def test_tuning_batch_600_runs_and_numbering():
    batch = tuning_batch()
    runs = expand_batch(batch)
    assert len(runs) == 600
    assert {task_label(t) for t in READOUT_TUNING_TASKS} == {
        "comp_L2_R2_n0.01_i100", "comp_L3_R3_n0.01_i101", "comp_L4_R2_n0.01_i102"}
    assert {r["seed_index"] for r in runs} == {100, 101, 102, 103, 104}
    assert all(r["budget"] == 1e10 and r["checkpoint_every"] > 0 for r in runs)
    # elements of 5 runs: one arm, configuration and task; 1-60 trees_ro, 61-120 a5_ro
    for e in range(1, 121):
        el = runs[(e - 1) * 5: e * 5]
        assert len({(r["arm"], r["tuning_config"], task_label(r["task"])) for r in el}) == 1
        assert el[0]["arm"] == ("trees_ro" if e <= 60 else "a5_ro")
    assert runs[0]["tuning_config"] == 0 and runs[60 * 5]["tuning_config"] == 0


def test_committed_tuning_config_is_regenerated_identically(tmp_path, monkeypatch):
    m = _script("make_readout_controls")
    monkeypatch.setattr(m, "OUT", tmp_path)
    m.write_tuning()
    assert (tmp_path / "readout_tuning.yaml").read_bytes() == \
        (ROOT / "configs" / "wp2" / "readout_tuning.yaml").read_bytes()


# ---- existing campaign untouched ----------------------------------------------------------
def test_existing_wp2_configs_regenerate_identically(tmp_path, monkeypatch):
    wp2 = ROOT / "configs" / "wp2"
    tun = _script("make_tuning")
    monkeypatch.setattr(tun, "OUT", tmp_path)
    tun.write()
    assert (tmp_path / "tuning.yaml").read_bytes() == (wp2 / "tuning.yaml").read_bytes()
    scr = _script("make_screening")
    (tmp_path / "tuned.yaml").write_bytes((wp2 / "tuned.yaml").read_bytes())
    monkeypatch.setattr(scr, "OUT", tmp_path)
    scr.write(10)
    assert (tmp_path / "screening.yaml").read_bytes() == (wp2 / "screening.yaml").read_bytes()
    # checksums of the committed files at the parent commit (b1fbd9f)
    md5 = {n: hashlib.md5((wp2 / f"{n}.yaml").read_bytes()).hexdigest() for n in ("screening", "tuning", "tuned")}
    assert md5 == {"screening": "8ddaeba0b9e058e8f1ba9b3633bcdab5", "tuning": "8b206b765313e6fd48291f78d27a60a0",
                   "tuned": "f3e300763223a5a3bfdb057b44f2f37e"}


def test_screening_run_ids_unchanged():
    ids = [run_id(c) for c in expand_batch(yaml.safe_load((ROOT / "configs" / "wp2" / "screening.yaml").read_text()))]
    assert len(ids) == len(set(ids)) == 18720
    assert hashlib.md5("\n".join(ids).encode()).hexdigest() == "cc786609221b78d4bffbd37aa59d1b1d"
    done = set(pd.read_csv(ROOT / "reports" / "wp2-screening" / "final_runs.csv.gz", usecols=["run_id"]).run_id)
    assert done == set(ids)  # every screening run (the committed table) under the same id


# ---- main campaign and the rule -----------------------------------------------------------
FAKE_TUNED = {a: {"tuning_config": 0, "mean_rank": 1.0, "arm_params": config0(a)} for a in ARMS}


def test_main_batch_1920_runs_and_numbering():
    m = _script("make_readout_controls")
    runs = expand_batch(m.main_batch(FAKE_TUNED))
    assert len(runs) == 1920
    tasks = {task_label(r["task"]) for r in runs}
    assert len(tasks) == 48 and all(t.startswith("comp_") and t.endswith("_i0") for t in tasks)
    assert not tasks & {task_label(t) for t in READOUT_TUNING_TASKS}  # no tuning instance
    assert {r["seed_index"] for r in runs} == set(range(10))
    assert {r["budget"] for r in runs} == {1e9, 1e10}
    # elements of 10 runs: one arm, budget and task; 1-96 trees_ro, 97-192 a5_ro, 1e9 before 1e10
    for e in range(1, 193):
        el = runs[(e - 1) * 10: e * 10]
        assert len({(r["arm"], r["budget"], task_label(r["task"])) for r in el}) == 1
        assert el[0]["arm"] == ("trees_ro" if e <= 96 else "a5_ro")
        assert el[0]["budget"] == (1e9 if (e - 1) % 96 < 48 else 1e10)
    assert not {run_id(r) for r in runs} & {run_id(r) for r in expand_batch(tuning_batch())}


def test_main_batch_needs_both_arms():
    m = _script("make_readout_controls")
    with pytest.raises(SystemExit):
        m.main_batch({"trees_ro": FAKE_TUNED["trees_ro"]})


def test_rule_on_screening_a5_against_a1_gives_19_of_52():
    """The plan's reference point: by this test, A5 beats A1 on 19 of 52 tasks
    (17 of 48 regression; 11-mux and parity-6 of the Boolean), A1 beats A5 on 9."""
    m = _script("make_readout_controls")
    d = pd.read_csv(ROOT / "reports" / "wp2-screening" / "final_runs.csv.gz")
    d = d[d.arm.isin(["a1", "a5"]) & d.budget.isin(m.BUDGETS)].copy()
    kind = d.task.map(lambda t: "mux" if t.startswith("mux") else "parity" if t.startswith("parity") else "comp")
    d["err"] = [m.run_score(r, {"task": {"kind": k}, "budget": r["budget"]}) for (_, r), k in zip(d.iterrows(), kind)]
    planned = [task_label(t) for t in m.main_tasks() + m.boolean_tasks()]
    table, wins = m.rule_table(d, "a5", "a1", m.BUDGETS, planned)
    assert len(wins) == 52
    assert sum(v >= 1 for v in wins.values()) == 19
    assert sum(wins[t] >= 1 for t in planned[:48]) == 17
    assert {t for t in planned[48:] if wins[t]} == {"parity6", "mux11"}
    assert table.groupby("task")["a1_beats"].any().sum() == 9


def _fake_main(tmp_path, monkeypatch, m, drop=0, a5_better=True):
    out = tmp_path / "wp2"
    out.mkdir()
    (out / "readout_controls.yaml").write_text(yaml.safe_dump(m.main_batch(FAKE_TUNED)))
    (out / "screening.yaml").write_bytes((ROOT / "configs" / "wp2" / "screening.yaml").read_bytes())
    monkeypatch.setattr(m, "OUT", out)
    res = tmp_path / "res"
    runs = expand_batch(yaml.safe_load((out / "readout_controls.yaml").read_text()))
    for c in runs[: len(runs) - drop]:
        d = res / run_id(c)
        d.mkdir(parents=True)
        good = (c["arm"] == "a5_ro") == a5_better
        pd.DataFrame([{"test_mse": (0.1 if good else 1.0) + 0.001 * c["seed_index"]}]).to_parquet(d / "final.parquet")
    return res


def test_rule_counts_over_52_and_passes(tmp_path, monkeypatch, capsys):
    m = _script("make_readout_controls")
    res = _fake_main(tmp_path, monkeypatch, m)
    table, verdict, n = m.test(str(res))
    assert set(table.task) == {task_label(t) for t in m.main_tasks() + m.boolean_tasks()}
    assert n == 48 + 2 and verdict is True  # every regression task, plus mux11 and parity6
    assert "-> PASS" in capsys.readouterr().out


def test_rule_fails_when_trees_win(tmp_path, monkeypatch):
    m = _script("make_readout_controls")
    res = _fake_main(tmp_path, monkeypatch, m, a5_better=False)
    _, verdict, n = m.test(str(res))
    assert n == 2 and verdict is False


def test_rule_incomplete_on_a_missing_run(tmp_path, monkeypatch, capsys):
    m = _script("make_readout_controls")
    res = _fake_main(tmp_path, monkeypatch, m, drop=1)
    with pytest.raises(SystemExit, match="incomplete"):
        m.test(str(res))
    _, verdict, n = m.test(str(res), allow_partial=True)
    assert verdict is None and "INCOMPLETE" in capsys.readouterr().out


def test_rule_incomplete_on_a_missing_boolean_run(tmp_path, monkeypatch):
    m = _script("make_readout_controls")
    res = _fake_main(tmp_path, monkeypatch, m)
    d = pd.read_csv(ROOT / "reports" / "wp2-screening" / "final_runs.csv.gz")
    gone = d[(d.arm == "a5") & (d.task == "parity7") & (d.budget == 1e9)].run_id.iloc[0]
    d[d.run_id != gone].to_csv(tmp_path / "scr.csv.gz", index=False)
    with pytest.raises(SystemExit, match="incomplete"):
        m.test(str(res), screening=str(tmp_path / "scr.csv.gz"))


def test_tuned_refuses_incomplete_results(tmp_path, monkeypatch):
    m = _script("make_readout_controls")
    monkeypatch.setattr(m, "OUT", tmp_path)
    monkeypatch.setattr(m, "REPORT", tmp_path / "rep")
    (tmp_path / "readout_tuning.yaml").write_text(yaml.safe_dump(tuning_batch()))
    with pytest.raises(SystemExit, match="incomplete"):
        m.tuned(str(tmp_path / "none"))
    m.tuned(str(tmp_path / "none"), allow_partial=True)
    assert not (tmp_path / "readout_tuned.yaml").exists() and not (tmp_path / "rep").exists()
