"""Tuning of `a4_noread` (docs/weather-a4-plan.md, Stage 0a): the same
procedure and ranges as A4's tuning (`tuning.py`).

* 20 distinct configurations, 5 seeds (indices 100-104), budget 1e10, ranked
  by median validation error per task, mean rank over tasks
  (`tuning.rank_configs`).
* Tuning tasks: the three synthetic tuning tasks (instances 100-102). Even-5
  is left out: the plan names three synthetic tasks (300 runs), and the
  readout does not exist on Boolean tasks. No screening or Stage 0 task is
  used.
* The configurations ARE A4's 20 tuning configurations
  (`tuning.configurations("a4")`, same seed and draws: operator rates from a
  flat Dirichlet, k in {10, 14, 20, 24}), with `window` and `input_trees`
  dropped because the arm fixes them at 0 and k. Configuration 0 is A4's
  default (k = 20). So the candidate settings of the two arms differ only
  in the reads, as the arms do.
"""
from __future__ import annotations

from .tuning import TUNING_BUDGET, TUNING_SEEDS, TUNING_TASKS
from .tuning import configurations as a4_configurations

ARM = "a4_noread"
N_CONFIGS = 20
NOREAD_TUNING_TASKS = [t for t in TUNING_TASKS if t["kind"] == "comp"]  # instances 100-102
DROPPED = ("window", "input_trees")


def configurations() -> list[dict]:
    """A4's 20 tuning configurations without the reads."""
    out = [{k: v for k, v in c.items() if k not in DROPPED} for c in a4_configurations("a4")]
    assert len(out) == N_CONFIGS
    return out


def effective(params: dict) -> str:
    """The settings the arm actually runs with (on a regression task)."""
    import dataclasses
    import json
    from types import SimpleNamespace

    from ..core.primitives import regression_set
    from .runner import build_arm

    a = build_arm(ARM, SimpleNamespace(pset=regression_set(5)), params)
    c = dataclasses.asdict(a.a4)
    c.pop("extra", None)
    c["macro_block"] = a.macro_block
    return json.dumps(c, sort_keys=True, default=str)


def tuning_batch() -> dict:
    """The a4_noread tuning campaign as one batch config
    (20 configurations x 3 tasks x 5 seeds = 300 runs)."""
    cases = [{"arm": ARM, "arm_params": cfg, "tuning_config": i} for i, cfg in enumerate(configurations())]
    return {"base": {"budget": TUNING_BUDGET, "pop_size": "auto", "max_generations": 10 ** 9,
                     "checkpoint_every": 25},
            "cases": cases, "grid": {"task": NOREAD_TUNING_TASKS}, "seeds": TUNING_SEEDS}
