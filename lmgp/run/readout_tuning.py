"""Equal-effort tuning of the two readout controls, `trees_ro` and `a5_ro`
(docs/readout-controls-plan.md, section 2): the procedure of `tuning.py`,
with its own ranges and its own fixed seed.

* 20 distinct configurations per arm, 5 seeds (indices 100-104), budget
  1e10, ranked by median validation error (`tuning.rank_configs`).
* Tuning tasks: the three synthetic tuning tasks (instances 100-102). Even-5
  is left out because the readout does not exist on Boolean tasks. No
  screening task is used.
* Configuration 0 is the parent's tuned setting (configs/wp2/tuned.yaml: A1
  for `trees_ro`, A5 for `a5_ro`) with k = 20, A4's tuned width. The feature
  trees' starting depth is new to both arms; configuration 0 takes the
  smallest range offered (trees_ro 1-2, which is also A4's starting depth;
  a5_ro 0-1).
* Ranges:
  - trees_ro: A1's ranges (crossover rate 0.5-1, mutation depth 2-5);
    k in {4, 8, 12, 20}; starting depth 1 to d, d in {2, 3, 4}.
  - a5_ro: A5's ranges (five operator rates, modules per level 4/8/12,
    module depth 2/3/4, mutation depth 1/2/3); k in {4, 8, 12, 20}; feature
    trees start at depth 0 to d, d in {1, 2}.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .tuning import TUNING_BUDGET, TUNING_SEEDS, TUNING_TASKS, _rates

N_CONFIGS = 20
READOUT_TUNING_SEED = 20261204
ARMS = ["trees_ro", "a5_ro"]
PARENT = {"trees_ro": "a1", "a5_ro": "a5"}
K_VALUES = [4, 8, 12, 20]
READOUT_TUNING_TASKS = [t for t in TUNING_TASKS if t["kind"] == "comp"]  # instances 100-102
TUNED = Path(__file__).resolve().parents[2] / "configs" / "wp2" / "tuned.yaml"


def config0(arm: str) -> dict:
    """The parent's tuned setting with k = 20 (see the module docstring)."""
    parent = yaml.safe_load(TUNED.read_text())[PARENT[arm]]["arm_params"]
    if arm == "trees_ro":
        # A1's init_depth is a whole tree's starting depth, not a feature tree's: not carried over.
        return {"p_crossover": parent["p_crossover"], "mutation_depth": parent["mutation_depth"],
                "n_trees": 20, "init_depth": [1, 2]}
    if arm == "a5_ro":
        return {**parent, "n_trees": 20, "init_depth": [0, 1]}
    raise ValueError(arm)


def sample(arm: str, rng: np.random.Generator) -> dict:
    """One random configuration (arm_params) for `arm`."""
    if arm == "trees_ro":
        return {"p_crossover": round(float(rng.uniform(0.5, 1.0)), 3),
                "mutation_depth": int(rng.integers(2, 6)),
                "n_trees": int(rng.choice(K_VALUES)),
                "init_depth": [1, int(rng.choice([2, 3, 4]))]}
    if arm == "a5_ro":
        p = _rates(rng, ["p_crossover", "p_mutation", "p_rewire", "p_encapsulate", "p_delete"])
        p.update({"max_modules": int(rng.choice([4, 8, 12])),
                  "module_max_depth": int(rng.choice([2, 3, 4])),
                  "mutation_depth": int(rng.choice([1, 2, 3])),
                  "n_trees": int(rng.choice(K_VALUES)),
                  "init_depth": [0, int(rng.choice([1, 2]))]})
        return p
    raise ValueError(arm)


def effective(arm: str, params: dict) -> str:
    """The settings the arm actually runs with (on a regression task): two
    configurations are duplicates if these strings are equal."""
    import dataclasses
    import json
    from types import SimpleNamespace

    from ..core.primitives import regression_set
    from .runner import build_arm

    a = build_arm(arm, SimpleNamespace(pset=regression_set(5)), params)
    c = dataclasses.asdict(a.rc)
    c.pop("extra", None)
    return json.dumps(c, sort_keys=True, default=str)


def configurations(arm: str) -> list[dict]:
    """Configuration 0, then 19 random ones, all distinct in the settings
    actually used (redrawn on a duplicate)."""
    rng = np.random.default_rng([READOUT_TUNING_SEED, ARMS.index(arm)])
    c0 = config0(arm)
    out, seen = [c0], {effective(arm, c0)}
    for _ in range(10_000):
        if len(out) == N_CONFIGS:
            return out
        p = sample(arm, rng)
        e = effective(arm, p)
        if e not in seen:
            seen.add(e)
            out.append(p)
    raise RuntimeError(f"{arm}: fewer than {N_CONFIGS} distinct configurations in its tuning space")


def tuning_batch() -> dict:
    """The readout tuning campaign as one batch config (cases = arm x config;
    2 x 20 x 3 tasks x 5 seeds = 600 runs)."""
    cases = [{"arm": arm, "arm_params": cfg, "tuning_config": i}
             for arm in ARMS for i, cfg in enumerate(configurations(arm))]
    return {"base": {"budget": TUNING_BUDGET, "pop_size": "auto", "max_generations": 10 ** 9,
                     "checkpoint_every": 25},
            "cases": cases, "grid": {"task": READOUT_TUNING_TASKS}, "seeds": TUNING_SEEDS}
