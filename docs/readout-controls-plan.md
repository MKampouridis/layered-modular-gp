# Readout controls: experiment plan

**Status: APPROVED by Michael on 4 December 2026, as written, with the first option on every point below.** Written by Claude (Fable). It serves the decision in `docs/progress.md` (4 December). Figures marked † are mine, recomputed from `reports/wp2-screening/final_runs.csv.gz`; Opus checks them before the build.

## 1. Question, rule and outcomes

**Question.** When both sides are given A4's least-squares readout, does A5's hierarchy still beat plain trees? The screening could not say: A4 had the lowest error on 44 of 52 tasks, and its readout and its modular structure were never separated.

**Rule (fixed 4 December, copied unchanged).** "G2b runs only if A5 with the readout beats independent trees with the readout, by G2's test at one or both budgets, on at least 26 of 52 tasks. Otherwise the hierarchy line stops and the screening is written up."

**How G2's test applies** (`docs/wp2-design.md` §6; `scripts/make_screening.py`, function `g2`). The new arms are `trees_ro` (independent trees with the readout) and `a5_ro` (A5 with the readout).
- `trees_ro` plays A1's role; `a5_ro` is the arm tested.
- Per task and budget: a one-sided Mann–Whitney U on the per-run score (test MSE), 10 runs against 10, the alternative being that `a5_ro` is lower. Same SciPy call as G2.
- Holm adjustment within the task over the budgets run. Here that is two (1e9, 1e10); G2 had four.
- `a5_ro` beats `trees_ro` at a budget if the adjusted p is below 0.05 and its median is lower.
- A task counts if that holds at 1e9, at 1e10 or at both. (G2 asked for two budgets of four, so this is the easier test, as the rule says.)
- The count is over all 52 planned tasks. A missing run gives INCOMPLETE, never a verdict.
- Only this direction enters the rule. The reverse (trees beat A5) is reported.

**Outcomes.**
- 26 or more: G2b is planned (its own written plan and Michael's yes, with the conditions of 3 December).
- Fewer than 26: the hierarchy line stops. The screening is written up, with these controls as its evidence on the readout.
- Either way Stage 3 stays dropped, and the controls go into the write-up.

**Open point for Michael: the four Boolean tasks.** A4 has no readout on Boolean tasks (its last tree is the output), so "with A4's readout" changes nothing there: `a5_ro` is A5 and `trees_ro` is A1. I propose no new Boolean runs. The rule takes the existing A1 and A5 screening runs for parity-6, 7, 8 and 11-mux at 1e9 and 1e10. That result is already known†: A5 beats A1 on 11-mux (both budgets) and parity-6 (1e10), and not on parity-7 or 8. So `a5_ro` needs 24 of the 48 regression tasks. The stricter reading counts the Boolean tasks as not won (26 of 48). The two readings differ only if the regression count is 24 or 25.

**Reference point†.** By this same test on the screening runs, without any readout, A5 beats A1 on 19 of 52 tasks (17 of 48 regression) and A1 beats A5 on 9.

## 2. The two arms

Both arms are one frame: **k feature trees under A4's readout**. They differ only in what a feature tree may read.

| | `trees_ro` | `a5_ro` |
| --- | --- | --- |
| Feature trees | k independent trees | A5's output tree, k of them |
| A feature tree reads | the raw inputs and constants only; no tree reads another | level L of an A5 module library (L = 4, strict levels), exactly as A5's output tree does |
| Below the feature trees | nothing | A5 unchanged: modules, levels, limits, pruning |
| Operators | subtree crossover with the partner's tree of the same index; subtree mutation (A1's two operators, per tree) | A5's five operators; crossover pairs output trees by index |
| With k = 1 | costs what the same A1 tree costs | costs what the same A5 program costs |

- **Relation to A4.** `trees_ro` is A4 with every read between trees removed. A4's limit of depth 2 per tree is lifted to the shared caps, because A4 gets its depth from those reads; without them a depth-2 tree could not express a target deeper than 2, and `a5_ro` would win by construction. A check on the committed code† shows A4's class already gives this arm with a window of 0, so A4 itself needs no edit.
- **Relation to A5.** `a5_ro` is A5 with one change: k output trees, combined by the readout, where A5 has one output tree and linear scaling. Output trees still read only level L, so the hierarchy stays strict. Modules read by several output trees are shared and charged once.
- **A4's readout, unchanged** (`linear_readout`, `ReadoutGraph`). Prediction = a + Σ wᵢ Fᵢ over the k feature trees. It is fitted by ridge least squares on the 256 training cases at every program evaluation (columns standardised, penalty 1e-6 × n; a constant or non-finite column gets weight 0). The weights fitted on training are kept with the program for validation and test.
- **Compute counter: no change of semantics [flag, for the record].** As for A4: the fit is not charged (linear scaling is not either); the k − 1 terms beyond a + b·f are charged 3(k − 1) nodes per case, in cost and in expanded size, even at weight 0; depth follows A4's rule. Cost per case = active module bodies, once each + the k feature trees + 3(k − 1).
- **Shared with every arm.** One counter; caps of 500 expanded nodes and depth 17 (readout nodes included); epsilon-lexicase; the population rule; champion chosen on validation; the offspring rule (within caps, different from both parents in active code).
- **Tuning is needed.** Both arms have settings no tuning has seen (k, the feature trees' starting depth), and every screened arm had 20 configurations. Same procedure as wp2-design §6: 20 distinct configurations per arm, 5 seeds (indices 100–104), budget 1e10, ranked by median validation error. Tuning tasks: the three synthetic ones (instances 100–102). Even-5 is left out because the readout does not exist there. No screening task is used.
  - `trees_ro`: A1's ranges (crossover rate 0.5–1, mutation depth 2–5); k in {4, 8, 12, 20}; starting depth 1 to d, d in {2, 3, 4}.
  - `a5_ro`: A5's ranges (five operator rates, modules per level 4/8/12, module depth 2/3/4, mutation depth 1/2/3); k in {4, 8, 12, 20}; output trees start at depth 0 to d, d in {1, 2} (depth 0 is a bare read of a top-level module; 20 deeper trees would break the cap†).
  - Configuration 0 is the parent's tuned setting with k = 20, A4's tuned width.
- **Why the pair isolates hierarchy.** Both arms have the same readout, charge, caps, selection and tuning effort. The module levels under the feature trees are the only difference, so a win for `a5_ro` cannot come from the readout. Limits: the tuned k may differ between the arms; "hierarchy" means A5's design (strict levels, modules without arguments); the pair does not separate sharing from levels.

## 3. Runs

- **Tasks.** The 48 synthetic screening tasks (instance 0). The four Boolean tasks use existing runs (section 1).
- **Budgets.** 1e9 and 1e10. Justified†: A4's median error relative to A1 is 0.61 at 1e8, then 0.12, 0.11 and 0.14 from 1e9 to 1e11, so the readout effect is present from 1e9 and flat. A5's is 1.02, 0.86, 0.83, 0.85, with no trend. 1e11 would cost about ten times more (A4 and A5 took 2,650 CPU-hours there) for a rule that does not use it.
- **Seeds.** Indices 0–9 of `configs/seeds.txt`, as in the screening, so the new arms sit in the same grid as the nine screened arms. The test is unpaired and the task data do not depend on the seed. Tuning uses 100–104.
- **Count.** Main: 2 arms × 48 tasks × 2 budgets × 10 seeds = 1,920. Tuning: 2 × 20 × 3 × 5 = 600. Total 2,520.
- **CPU-hours**, from the screening's records on the 48 synthetic tasks (480 runs per arm and budget)†:

| Arm | 1e9: total, mean, longest (h) | 1e10: total, mean, longest (h) |
| --- | --- | --- |
| A4 | 10.1, 0.021, 0.05 | 118.3, 0.246, 0.70 |
| A5 | 20.5, 0.043, 0.25 | 155.4, 0.324, 1.41 |

  Taking `trees_ro` as A4 and `a5_ro` as A5: main 304 CPU-hours, tuning 171 (300 × 0.246 + 300 × 0.324). **About 480 CPU-hours; I would allow up to 700**, since `a5_ro` adds a fit per evaluation and poor tuning configurations can be slow. The review's 350 was A4 plus A5 on all 52 tasks (347) with no tuning.

## 4. Build (Opus), then CERES

**Files.** New: a program class beside `ReadoutGraph` in `lmgp/core/graph.py` (readout over the k output trees; modules below active only if reached); `lmgp/arms/readout_controls.py`; `lmgp/run/readout_tuning.py` (ranges, own fixed seed); `scripts/make_readout_controls.py` (modes `tuning`, `tuned`, `write`, `test`; it imports `holm` and `run_score` from `make_screening.py`); `tests/test_readout_controls.py`; configs `configs/wp2/readout_tuning.yaml`, `readout_tuned.yaml`, `readout_controls.yaml`. Changed: `build_arm` in `lmgp/run/runner.py` learns the two names (an error on a Boolean task). Not changed: `counter.py`, `scaling.py`, the existing arm files and classes, `tuning.py`, `make_screening.py`, `runs.sge`, `batch_tasks.py`, and the three existing wp2 configs.

**Tests that must pass.**
- The 246 existing tests, untouched.
- Existing arms and configs unchanged: `screening.yaml`, `tuned.yaml` and `tuning.yaml` byte-identical and regenerated identically; the 18,720 screening run ids unchanged; A1, A4 and A5 on one task at 1e8, seed 0, give the same units, evaluations, generations and test MSE as from the parent commit.
- Counter, as property tests on bred programs of both arms: cost per case equals the reference interpreter's count plus 3(k − 1); cost ≤ expanded size; identical programs cost the same; a module read several times is charged once; expanded size equals explicit inlining plus 3(k − 1); zero-weight columns are still charged; k = 1 matches the parent arm.
- Arms: offspring valid and within the caps after every operator; no read between trees in `trees_ro`; strict levels in `a5_ro`; deterministic per seed; a resumed checkpoint gives the same result.
- Campaign: 600 and 1,920 runs; 20 distinct configurations per arm; no tuning instance among the main tasks; `test` gives INCOMPLETE on a missing run and counts over 52; applied to A5 against A1 from the screening table it returns 19 of 52.
- A review of the new class and arms by a second agent that has not read this plan.

**Local check** (rag-server, `nice`): each arm on tuning instance 100 at 1e8, two seeds. Runs finish within budget, k weights are recorded, and the time per run is noted.

**CERES** (Sonnet helper, under the rules in `~/code/GP_STATUS.md`): push, `git pull` on CERES, `qstat` first. If another project has elements running, lower `-tc` so the total stays at or under 200. Every submission goes into `reports/wp2-readout-controls/collection.md`. Before each test submission, print the run ids of the test elements to confirm the numbering.

Tuning: 120 elements of 5 runs (one arm, configuration and task; 1–60 `trees_ro`, 61–120 `a5_ro`).

```bash
python scripts/ceres/batch_tasks.py status configs/wp2/readout_tuning.yaml --count 5 --out results/readout_tuning
qsub -t 1-61:60 -tc 2 -v CONFIG=configs/wp2/readout_tuning.yaml,COUNT=5,OUT=results/readout_tuning scripts/ceres/runs.sge   # test: elements 1 and 61
qsub -t 2-60 -tc 60 -v CONFIG=configs/wp2/readout_tuning.yaml,COUNT=5,OUT=results/readout_tuning scripts/ceres/runs.sge
qsub -t 62-120 -tc 60 -v CONFIG=configs/wp2/readout_tuning.yaml,COUNT=5,OUT=results/readout_tuning scripts/ceres/runs.sge
```

Then collect, `make_readout_controls.py tuned` (writes only if all 600 are present) and `write`; commit, push, pull. Main: 192 elements of 10 runs (one arm, budget and task; 1–96 `trees_ro`, 97–192 `a5_ro`, 1e9 before 1e10 within each).

```bash
python scripts/ceres/batch_tasks.py status configs/wp2/readout_controls.yaml --count 10 --out results/readout_controls
qsub -t 1-97:96 -tc 2 -v CONFIG=configs/wp2/readout_controls.yaml,COUNT=10,OUT=results/readout_controls scripts/ceres/runs.sge   # test: elements 1 and 97
qsub -t 2-96 -tc 60 -v CONFIG=configs/wp2/readout_controls.yaml,COUNT=10,OUT=results/readout_controls scripts/ceres/runs.sge
qsub -t 98-192 -tc 60 -v CONFIG=configs/wp2/readout_controls.yaml,COUNT=10,OUT=results/readout_controls scripts/ceres/runs.sge
```

## 5. What is reported

In `reports/wp2-readout-controls/`, committed:
- `rule.txt`: the table per task and budget, the count and the verdict (PASS, FAIL or INCOMPLETE), in the form of `g2.txt`. **Opus applies the rule as written and reports the count; it does not reinterpret it.**
- `collection.md` and `final_runs.csv.gz`, as for the screening; the tuning ranks and chosen configurations.
- `summary.md`, descriptive only and not part of the rule: the reverse direction; each new arm against A1, A4 and A5 from the screening at the same budgets; results by levels, reuse and noise; chosen k, model size, cost per case, evaluations.
- A dated entry in `docs/progress.md`.

Anything unexpected comes to Fable and Michael before a verdict is acted on, in particular a regression count of 24 or 25, or `trees_ro` failing to improve on A1 (the readout explanation would then be in doubt).

## 6. Prediction (recorded before any run)

- The line stops: about four chances in five. I expect `a5_ro` to win 8 to 18 of 52.
- `trees_ro` lands close to A4 (median error within a factor of 2 on most tasks): about seven in ten. That is the "readout, not hierarchy" result.
- Caveats that hold either way: the controls were chosen after the screening was read, on the same task instances; and the targets are sums, which favours a readout in both arms.

## For Michael to approve or change

1. The arms as defined: k feature trees under the readout, `a5_ro` being A5 with k output trees. (Alternative: the readout directly over A5's top-level modules, which makes k vary during a run.)
2. Independent trees are capped only by the shared caps, not at A4's depth 2.
3. Tuning both arms (600 runs, about 170 CPU-hours) on the three synthetic tuning tasks. (Alternative: no tuning, parents' settings and k = 20, about 300 CPU-hours in all; it departs from the equal-tuning rule.)
4. k tuned per arm from {4, 8, 12, 20}, so it may differ between the arms. (Alternative: k = 20 in both.)
5. Boolean tasks: existing A1 and A5 runs count, two wins already known, so 24 of 48 regression tasks decide. (Alternative: 26 of 48.)
6. Seeds 0–9 as in the screening; budgets 1e9 and 1e10 only.
7. Cost: 2,520 runs, about 480 CPU-hours (up to 700), against the review's 2,080 and 350.
8. The counter is unchanged; A4's readout charge is applied to two more arms.
9. Names: `trees_ro`, `a5_ro`; reports in `reports/wp2-readout-controls/`.
