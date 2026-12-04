"""The two readout controls (docs/readout-controls-plan.md, approved 4 Dec
2026): k feature trees under A4's readout, differing only in what a feature
tree may read.

* ``trees_ro``: k independent trees over the raw inputs and constants; no
  tree reads another. This is A4 with every read between trees removed, and
  with A4's depth limit of 2 per tree lifted: the trees are bounded only by
  the shared caps (500 expanded nodes and depth 17, readout included), as A1's
  tree is. Operators are A1's two, per tree: subtree crossover with the
  partner's tree of the same index (with probability ``p_crossover``) or
  subtree mutation, the tree being chosen in proportion to its size and the
  node by the 90/10 internal/leaf rule.
* ``a5_ro``: A5 with k output trees where A5 has one. The module library
  below is A5's, unchanged (strict levels 1..L, modules per level, body
  depth limits, pruning of unreachable modules); every feature tree reads
  only level L, exactly as A5's output tree does, and keeps A5's output-tree
  depth limit. Operators are A5's five; crossover pairs feature trees by
  index, and encapsulation may re-point a read of any feature tree.

Both arms use `FeatureReadoutGraph`, so the readout, its fit, its charge on
the counter (3(k - 1) nodes per case, as for A4), the caps and the shared
offspring rule (`acceptable`) are identical between them. Initialisation is
`HierArm.init_population` (as for A4): each feature tree's starting depth is
drawn uniformly from ``init_depth`` and the method alternates full/grow over
the population, falling back to grow if a full program breaks the caps.

The readout does not exist on Boolean tasks (A4's last tree is its output
there), so these arms run on regression tasks only.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from ..core.graph import REF, FeatureReadoutGraph
from ..core.primitives import PrimitiveSet
from .base import acceptable
from .hier import HierArm, HierArmConfig, _body_depth, _subtree_end


@dataclass
class TreesROConfig:
    n_trees: int = 20  # k
    init_depth: tuple[int, int] = (1, 2)  # starting depth of each tree, drawn per tree
    p_crossover: float = 0.9  # otherwise subtree mutation (A1's default)
    mutation_depth: int = 4  # A1's default
    p_internal: float = 0.9
    max_size: int = 500  # expanded nodes, readout included; identical across arms
    max_depth: int = 17  # expanded depth, readout included
    max_tries: int = 10
    extra: dict = field(default_factory=dict)


@dataclass
class A5ROConfig:
    n_trees: int = 20  # k
    init_depth: tuple[int, int] = (0, 1)  # starting depth of each feature tree, drawn per tree
    # A5's settings and defaults (HierArmConfig), connectivity strict:
    levels: int = 4
    min_modules: int = 1
    max_modules: int = 8
    init_modules: tuple[int, int] = (2, 4)
    module_init_depth: tuple[int, int] = (1, 2)
    module_max_depth: int = 4
    out_max_depth: int = 8  # stored depth of each feature tree (A5's output-tree limit)
    mutation_depth: int = 2
    p_crossover: float = 0.5
    p_mutation: float = 0.2
    p_rewire: float = 0.15
    p_encapsulate: float = 0.1
    p_delete: float = 0.05
    p_internal: float = 0.9
    max_size: int = 500
    max_depth: int = 17
    max_tries: int = 10
    extra: dict = field(default_factory=dict)


class ReadoutArm(HierArm):
    """A `HierArm` whose program ends in k feature trees under the readout.
    With ``levels = 0`` there are no modules and the trees read the inputs
    (`trees_ro`); with A5's levels the trees read level L (`a5_ro`)."""

    def __init__(self, pset: PrimitiveSet, h: HierArmConfig, n_trees: int, init_depth, rc, name: str,
                 tree_operators: bool):
        if pset.dtype is bool:
            raise ValueError(f"{name}: A4's readout does not exist on Boolean tasks")
        if h.connectivity != "strict" or not h.cached or h.frozen_below or h.private_copies:
            raise ValueError("readout controls use A5's strict, cached library")
        if n_trees < 1:
            raise ValueError("n_trees must be at least 1")
        if init_depth[0] < 0 or init_depth[1] < init_depth[0]:
            raise ValueError(f"bad init_depth {init_depth}")
        super().__init__(pset, h, name=name)
        self.k = int(n_trees)
        self.init_depth = (int(init_depth[0]), int(init_depth[1]))
        self.rc = rc  # the arm's own configuration (describe, tuning)
        self.tree_operators = tree_operators

    # ---- conversions -----------------------------------------------------------------
    def _pack(self, levels, codes, args) -> FeatureReadoutGraph:
        return FeatureReadoutGraph(self.pset, levels, codes, args)

    def _evolvable(self, levels):
        return list(range(len(levels) + self.k))  # every module and every feature tree

    # ---- validity ------------------------------------------------------------------------
    def is_valid(self, p) -> bool:
        cfg = self.cfg
        if not isinstance(p, FeatureReadoutGraph) or p.n_trees != self.k:
            return False
        if p.expanded_size() > cfg.max_size or p.depth() > cfg.max_depth:
            return False
        if not p.is_well_formed():
            return False
        L = cfg.levels
        counts = [0] * (L + 1)
        for l in p.levels:
            if not 1 <= l <= L:
                return False
            counts[l] += 1
        if any(c < cfg.min_modules or c > cfg.max_modules for c in counts[1:]):
            return False
        for b in range(len(p.codes)):
            lvl = p.levels[b] if b < p.n_modules else L + 1
            legal = set(self.targets(p.levels, lvl))
            for c, a in zip(p.codes[b], p.args[b]):
                if c == REF and a not in legal:
                    return False
            lim = cfg.out_max_depth if b >= p.n_modules else cfg.module_max_depth
            if _body_depth(p.codes[b], self.ar) > lim:
                return False
        return True

    # ---- initialisation ------------------------------------------------------------------
    def _random_program(self, out_depth, method, rng, frozen=None):
        """Modules as in A5 (`HierArm._random_program`), then k feature trees,
        each of a depth drawn from init_depth with the given method. The
        single output depth of `HierArm.init_population` is not used (the arm
        sets it to (1, 1), as A4 does)."""
        cfg = self.cfg
        L = cfg.levels
        levels, codes, args = [], [], []
        for lvl in range(1, L + 1):
            n = int(rng.integers(cfg.init_modules[0], cfg.init_modules[1] + 1))
            n = min(max(n, cfg.min_modules), cfg.max_modules)
            for _ in range(n):
                t = self.targets(levels, lvl)
                d = int(rng.integers(cfg.module_init_depth[0], cfg.module_init_depth[1] + 1))
                c, a = self._gen(t, d, "grow" if rng.random() < 0.5 else "full", rng)
                levels.append(lvl)
                codes.append(c)
                args.append(a)
        t = self.targets(levels, L + 1)
        for _ in range(self.k):
            d = int(rng.integers(self.init_depth[0], self.init_depth[1] + 1))
            c, a = self._gen(t, d, method, rng)
            codes.append(c)
            args.append(a)
        return self._finish(levels, codes, args)

    # ---- housekeeping --------------------------------------------------------------------
    def _finish(self, levels, codes, args) -> FeatureReadoutGraph:
        """`HierArm._finish` for k feature trees: sort modules by level, drop
        modules no feature tree reaches (keeping at least min_modules per
        level), re-index every REF."""
        L = self.cfg.levels
        n = len(levels)
        assert len(codes) == n + self.k
        outs = list(range(n, n + self.k))
        order = sorted(range(n), key=lambda k: levels[k])
        pos = {k: i for i, k in enumerate(order)}
        lv = [levels[k] for k in order]
        cd = [codes[k] for k in order] + [codes[f] for f in outs]
        ag = [[pos[a] if (c == REF and a >= 0) else a for c, a in zip(codes[k], args[k])] for k in order]
        ag += [[pos[a] if (c == REF and a >= 0) else a for c, a in zip(codes[f], args[f])] for f in outs]
        act = [False] * n
        stack = [a for f in outs for c, a in zip(cd[f], ag[f]) if c == REF and a >= 0]
        while stack:
            k = stack.pop()
            if not act[k]:
                act[k] = True
                stack.extend(a for c, a in zip(cd[k], ag[k]) if c == REF and a >= 0)
        keep = list(act)
        for lvl in range(1, L + 1):
            ks = [k for k in range(n) if lv[k] == lvl]
            need = self.cfg.min_modules - sum(keep[k] for k in ks)
            for k in [k for k in ks if not keep[k]][: max(0, need)]:
                keep[k] = True
        new = {}
        for k in range(n):
            if keep[k]:
                new[k] = len(new)
        out_lv = [lv[k] for k in range(n) if keep[k]]
        out_cd, out_ag = [], []
        for b in list(range(n)) + outs:
            if b < n and not keep[b]:
                continue
            a2 = []
            for c, a in zip(cd[b], ag[b]):
                if c == REF and a >= 0:
                    if a in new:
                        a = new[a]
                    else:  # a kept but inactive module read a removed one
                        a = [new[j] for j in range(n) if keep[j] and lv[j] == lv[a]][0]
                a2.append(a)
            out_cd.append(cd[b])
            out_ag.append(a2)
        return self._pack(out_lv, out_cd, out_ag)

    # ---- operators -------------------------------------------------------------------------
    def crossover(self, p1, p2, rng):
        """`HierArm.crossover`; a feature tree's partner is the tree of the
        same index in p2."""
        levels, codes, args = self._unpack(p1)
        b = self._choose_body(p1, rng)
        lvl = self._level_of(p1.levels, b)
        if b >= p1.n_modules:
            pb = p2.n_modules + (b - p1.n_modules)
        else:
            rank = [k for k, l in enumerate(p1.levels) if l == lvl].index(b)
            same = [k for k, l in enumerate(p2.levels) if l == lvl]
            pb = same[rank] if rank < len(same) else same[int(rng.integers(len(same)))]
        i = self._pick(codes[b], rng)
        ie = _subtree_end(codes[b], i, self.ar)
        j = self._pick(list(p2.codes[pb]), rng)
        je = _subtree_end(p2.codes[pb], j, self.ar)
        legal = self.targets(levels, lvl)
        lset = set(legal)
        sub_c = list(p2.codes[pb][j:je])
        sub_a = []
        for c, a in zip(sub_c, p2.args[pb][j:je]):
            if c == REF:
                a = self._map_ref(p2, a, p1, lset, legal, rng)
            sub_a.append(a)
        codes[b] = codes[b][:i] + sub_c + codes[b][ie:]
        args[b] = args[b][:i] + sub_a + args[b][ie:]
        return self._finish(levels, codes, args)

    def encapsulate(self, p, rng):
        """`HierArm.encapsulate`; for a level-L module, the re-pointed read may
        be in any feature tree."""
        L = self.cfg.levels
        levels, codes, args = self._unpack(p)
        mods = [k for k in self._evolvable(p.levels) if k < p.n_modules
                and sum(1 for l in levels if l == levels[k]) < self.cfg.max_modules
                and any(self.ar[c] > 0 for c in codes[k])]
        if not mods:
            return self.mutate(p, rng)
        m = mods[int(rng.integers(len(mods)))]
        lvl = levels[m]
        internal = [i for i, c in enumerate(codes[m]) if self.ar[c] > 0]
        i = internal[int(rng.integers(len(internal)))]
        ie = _subtree_end(codes[m], i, self.ar)
        new = len(levels)
        levels.append(lvl)
        codes.insert(new, codes[m][i:ie])
        args.insert(new, args[m][i:ie])
        n = new + 1  # modules now
        readers = [b for b in range(len(codes)) if (levels[b] if b < n else L + 1) == lvl + 1]
        sites = [(b, j) for b in readers for j, (c, a) in enumerate(zip(codes[b], args[b]))
                 if c == REF and a >= 0 and levels[a] == lvl]
        if not sites:
            sites = [(b, j) for b in readers for j, c in enumerate(codes[b]) if c == REF]
        if not sites:
            return self.mutate(p, rng)
        b, j = sites[int(rng.integers(len(sites)))]
        args[b][j] = new
        return self._finish(levels, codes, args)

    def vary(self, parents, rng):
        if not self.tree_operators:
            return super().vary(parents, rng)  # A5's five operators and rates
        # A1's rule (TreeArm.vary): crossover with probability p_crossover, else mutation
        p1, p2 = parents[0], parents[1]
        use_xo = rng.random() < self.rc.p_crossover
        for _ in range(self.cfg.max_tries):
            child = self.crossover(p1, p2, rng) if use_xo else self.mutate(p1, rng)
            if acceptable(self, child, parents):
                return child
        return p1

    def describe(self) -> dict:
        d = {"arm": self.name, "functions": [f.name for f in self.pset.functions],
             "n_vars": self.pset.n_vars, "erc": self.pset.erc, "readout": True}
        d.update({k: v for k, v in dataclasses.asdict(self.rc).items() if k != "extra"})
        return d


def make_trees_ro(pset: PrimitiveSet, cfg: TreesROConfig | None = None) -> ReadoutArm:
    c = cfg or TreesROConfig()
    # No modules; each tree's stored depth is bounded only by the shared depth cap.
    h = HierArmConfig(levels=0, connectivity="strict", out_init_depth=(1, 1), out_max_depth=c.max_depth,
                      mutation_depth=c.mutation_depth, p_crossover=c.p_crossover,
                      p_mutation=1.0 - c.p_crossover, p_rewire=0.0, p_encapsulate=0.0, p_delete=0.0,
                      p_internal=c.p_internal, max_size=c.max_size, max_depth=c.max_depth,
                      max_tries=c.max_tries)
    return ReadoutArm(pset, h, c.n_trees, c.init_depth, c, "trees_ro", tree_operators=True)


def make_a5_ro(pset: PrimitiveSet, cfg: A5ROConfig | None = None) -> ReadoutArm:
    c = cfg or A5ROConfig()
    hier = {f.name for f in dataclasses.fields(HierArmConfig)}
    p = {k: v for k, v in dataclasses.asdict(c).items() if k in hier}
    h = HierArmConfig(**{**p, "connectivity": "strict", "out_init_depth": (1, 1)})
    return ReadoutArm(pset, h, c.n_trees, c.init_depth, c, "a5_ro", tree_operators=False)


ARMS = {"trees_ro": (TreesROConfig, make_trees_ro), "a5_ro": (A5ROConfig, make_a5_ro)}
