"""`a4_noread`: A4 with every read between trees removed
(docs/weather-a4-plan.md, Stage 0a, approved 5 Dec 2026).

The arm is A4's class (`A4Arm`) with a window of 0 and every tree reading the
raw inputs, so that A4 and `a4_noread` differ only in the reads:

* same k trees, each of depth at most 2 (initial depth 1-2), the same ridge
  readout over all k trees (`ReadoutGraph`) and its charge on the counter;
* same three operators at the same rates: macro crossover, aligned subtree
  crossover on one tree, subtree mutation on one tree;
* same caps, offspring rule and initialisation.

The one place where A4's code uses the window for something other than reads
is macro crossover, which draws the partner's tree from the same block of
`window` trees. Here the block keeps A4's size, k // 2 (every A4
configuration, tuned or default, has window = k // 2), so macro crossover
moves trees exactly as in A4. Without this a window of 0 would divide by zero.

On Boolean tasks the output is the last tree, as for A4.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

from ..core.graph import REF
from ..core.primitives import PrimitiveSet
from .a4_mmtgp import A4Arm, A4Config


@dataclass
class A4NoReadConfig:
    """A4Config without `window` and `input_trees` (fixed at 0 and k)."""
    n_trees: int = 20
    init_depth: tuple[int, int] = (1, 2)
    max_tree_depth: int = 2
    mutation_depth: int = 2
    p_macro: float = 0.25
    p_crossover: float = 0.65
    p_mutation: float = 0.10
    p_internal: float = 0.9
    max_size: int = 500
    max_depth: int = 17
    max_tries: int = 10
    extra: dict = field(default_factory=dict)

    def a4_config(self) -> A4Config:
        """The A4 configuration this arm runs: no window, every tree reads the inputs."""
        return A4Config(window=0, input_trees=self.n_trees, **asdict(self))


class A4NoReadArm(A4Arm):
    def __init__(self, pset: PrimitiveSet, cfg: A4NoReadConfig, name: str = "a4_noread"):
        if cfg.n_trees < 2:
            raise ValueError("a4_noread needs at least 2 trees (macro block k // 2)")
        self.nr = cfg
        self.macro_block = cfg.n_trees // 2
        super().__init__(pset, cfg.a4_config(), name=name)

    def macro_crossover(self, p1, p2, rng):
        """A4's macro crossover with A4's block size k // 2 in place of the
        window (same draws, in the same order)."""
        c, blk = self.a4, self.macro_block
        levels, codes, args = self._unpack(p1)
        x = int(rng.integers(c.n_trees))
        lo = (x // blk) * blk
        y = int(rng.integers(lo, min(lo + blk, c.n_trees)))
        legal = self.targets(levels, x + 1)
        lset = set(legal)
        codes[x] = list(p2.codes[y])
        args[x] = [(a if (cc != REF or a in lset) else legal[int(rng.integers(len(legal)))])
                   for cc, a in zip(p2.codes[y], p2.args[y])]
        return self._pack(levels, codes, args)

    def describe(self) -> dict:
        d = super().describe()
        d["macro_block"] = self.macro_block
        return d


def make_a4_noread(pset: PrimitiveSet, cfg: A4NoReadConfig | None = None, **overrides) -> A4NoReadArm:
    return A4NoReadArm(pset, replace(cfg or A4NoReadConfig(), **overrides))
