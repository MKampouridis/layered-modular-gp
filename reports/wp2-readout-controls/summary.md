# WP2 readout controls: descriptive summary

Written by Claude (Fable), 5 December 2026. Plan: `docs/readout-controls-plan.md`, section 5. **Descriptive only. Nothing here is part of the rule**; the verdict is in `rule.txt` (FAIL: 22 of 52, 26 needed).

- Sources: `final_runs.csv.gz` in this folder (1,920 runs, `trees_ro` and `a5_ro`) and `reports/wp2-screening/final_runs.csv.gz` (A1, A4, A5; the four Boolean tasks).
- Every count uses the rule's test: one-sided Mann–Whitney U on test MSE, 10 runs against 10, Holm over the two budgets within the task, adjusted p below 0.05 and a lower median; a task counts if that holds at 1e9, at 1e10 or both.
- "Ratio" is the first arm's median test MSE divided by the second's, per task; the figure given is the median of that over the tasks. Below 1 means the first arm has the lower error.
- All comparisons were chosen after the screening was read, on the same task instances, and none is corrected for the number of comparisons made here.
- Script: `ro_summary.py` in this folder (run from the repo root with the project environment). It reproduces the rule's counts from the two tables (22 of 52; reverse 13).

## 1. `a5_ro` against `trees_ro`, both directions

| | `a5_ro` beats `trees_ro` | `trees_ro` beats `a5_ro` |
| --- | --- | --- |
| All 52 tasks | 22 | 13 |
| 48 regression tasks | 20 | 11 |
| 4 Boolean tasks (screening A5 and A1) | 2 (parity-6, 11-mux) | 2 (parity-7, parity-8) |
| Regression, at 1e9 | 6 | 11 |
| Regression, at 1e10 | 17 | 1 |
| Regression, at both budgets | 3 | 1 |

- On 19 of 52 tasks neither arm beats the other. On 2 (L3 R3, noise 0 and 10%) each beats the other: `trees_ro` at 1e9, `a5_ro` at 1e10.
- Ratio `a5_ro` / `trees_ro` over the 48 regression tasks: 0.99 at 1e9 (middle half of tasks 0.47–1.68) and 0.76 at 1e10 (0.39–1.02). `a5_ro` has the lower median on 24 tasks at 1e9 and 35 at 1e10.
- The two budgets differ. At 1e9 `trees_ro` wins more often; at 1e10 `a5_ro` does, 17 to 1. The rule counted either budget, so both are already in the 20.

## 2. By levels, reuse and noise (48 regression tasks)

Wins are `a5_ro` / `trees_ro`; 12 tasks per level of L and of R, 16 per noise level.

| | `a5_ro` wins | `trees_ro` wins | ratio at 1e9 | ratio at 1e10 |
| --- | --- | --- | --- | --- |
| L = 1 | 6 | 1 | 0.85 | 0.77 |
| L = 2 | 6 | 4 | 0.74 | 0.64 |
| L = 3 | 6 | 3 | 0.99 | 0.51 |
| L = 4 | 2 | 3 | 1.19 | 1.06 |
| R = 1 | 8 | 0 | 0.31 | 0.56 |
| R = 2 | 6 | 1 | 0.89 | 0.53 |
| R = 3 | 3 | 4 | 1.51 | 0.91 |
| R = 4 | 3 | 6 | 1.26 | 0.96 |
| noise 0 | 7 | 4 | 0.99 | 0.50 |
| noise 1% | 6 | 3 | 0.94 | 0.82 |
| noise 10% | 7 | 4 | 1.00 | 0.76 |

Wins by cell (`a5_ro` / `trees_ro`, three noise levels per cell):

| | R = 1 | R = 2 | R = 3 | R = 4 |
| --- | --- | --- | --- | --- |
| L = 1 | 3/0 | 0/1 | 1/0 | 2/0 |
| L = 2 | 3/0 | 3/0 | 0/1 | 0/3 |
| L = 3 | 2/0 | 1/0 | 2/3 | 1/0 |
| L = 4 | 0/0 | 2/0 | 0/0 | 0/3 |

- `a5_ro` does best where the target has least reuse (R = 1: 8 to 0) and worst where it has most (R = 4: 3 to 6).
- It does no better on deeper targets: L = 4 is its weakest level (2 to 3).
- Noise makes no visible difference to the counts.

## 3. The new arms against A1, A4 and A5 (48 regression tasks, same budgets)

"Wins" is the first arm / the second arm. "Within ×2" is the number of tasks whose ratio lies between 0.5 and 2.

| Comparison | Wins, either budget | Wins at 1e9 | Wins at 1e10 | Ratio at 1e9 | Ratio at 1e10 | Within ×2 (1e9, 1e10) |
| --- | --- | --- | --- | --- | --- | --- |
| `trees_ro` vs A1 | 41 / 3 | 34 / 3 | 35 / 3 | 0.44 | 0.32 | 18, 13 |
| `trees_ro` vs A4 | 8 / 34 | 6 / 30 | 5 / 33 | 1.75 | 2.06 | 24, 22 |
| `trees_ro` vs A5 | 32 / 4 | 25 / 3 | 28 / 2 | 0.68 | 0.46 | 25, 22 |
| `a5_ro` vs A1 | 43 / 3 | 30 / 3 | 41 / 2 | 0.65 | 0.22 | 26, 15 |
| `a5_ro` vs A4 | 9 / 30 | 6 / 30 | 8 / 22 | 2.31 | 1.57 | 20, 25 |
| `a5_ro` vs A5 | 36 / 2 | 20 / 1 | 34 / 1 | 0.82 | 0.26 | 29, 21 |
| For reference: A4 vs A1 | 43 / 3 | 43 / 3 | 42 / 3 | 0.12 | 0.11 | 13, 8 |
| For reference: A5 vs A1 | 17 / 7 | 14 / 4 | 11 / 6 | 0.86 | 0.83 | 33, 28 |

**Does `trees_ro` improve on A1? Yes.** It beats A1 on 41 of 48 regression tasks and loses on 3 (L1 R3 at noise 1% and 10%; L1 R4 at noise 10%). Its median error is 0.44 of A1's at 1e9 and 0.32 at 1e10. The plan's trigger ("`trees_ro` failing to improve on A1") is not met.

Further points:
- **The readout helps both parents.** `a5_ro` beats A5 on 36 of 48 and A1 on 43 of 48.
- **Neither control reaches A4.** A4 beats `trees_ro` on 34 of 48 and `a5_ro` on 30 of 48. `trees_ro`'s error is about twice A4's (ratio 1.75 and 2.06), and within a factor of 2 of A4 on 24 and 22 of 48 tasks. A1's error is 8 to 9 times A4's (A4 / A1 = 0.12 and 0.11).
- `trees_ro` against A4 by level: at L = 1 `trees_ro` wins 8 and A4 4; at L = 2, 3 and 4 `trees_ro` wins none and A4 wins 12, 9 and 9 of 12.
- The arms differ from A4 in more than the reads between trees: A4 has k = 20 and trees of depth 2, `trees_ro` k = 12 and `a5_ro` k = 8 with deeper trees, and each was tuned separately. The A4 runs come from commit `30ef77c`, the controls from `a66e357`.
- Lowest median test MSE among the five arms, by task: at 1e9 A4 37, `a5_ro` 4, `trees_ro` 4, A1 3; at 1e10 A4 34, `a5_ro` 9, A1 2, A5 2, `trees_ro` 1.
- Median over the 48 tasks of the task's median test MSE:

| Budget | A1 | A5 | `trees_ro` | `a5_ro` | A4 |
| --- | --- | --- | --- | --- | --- |
| 1e9 | 0.236 | 0.102 | 0.0239 | 0.0274 | 0.00355 |
| 1e10 | 0.0356 | 0.0252 | 0.00371 | 0.00218 | 0.00239 |

## 4. Chosen settings, model size, cost and evaluations

**Tuning** (`tuning_ranks.csv`, `configs/wp2/readout_tuned.yaml`; 20 configurations per arm, 3 tuning tasks, 5 seeds, 1e10):
- `trees_ro`: configuration 5, mean rank 4.33 (next: 14 at 5.00). **k = 12**, starting depth 1–4, crossover rate 0.743, mutation depth 5.
- `a5_ro`: configuration 6, mean rank 1.67, tied with configuration 13. **k = 8**, output trees start at depth 0–2, 12 modules per level, module depth 3, mutation depth 2.
- Configuration 0 (the parent's settings with k = 20) ranked 12.33 for `trees_ro` and 6.00 for `a5_ro`.
- k is fixed per arm, so it differs between the arms (12 against 8), as the plan allowed.

**Per arm and budget** (480 runs each; medians over runs unless stated). Expanded size is the capped quantity (500). Cost per case is the mean over a run's evaluated programs: units ÷ evaluations ÷ 256 training cases.

| Arm | Budget | Expanded size (median, max) | Runs at 450 or more | Stored size | Depth | Cost per case | Evaluations | Generations | CPU-hours (total) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `trees_ro` | 1e9 | 116.5, 211 | 0 | 116.5 | 8 | 118 | 33,200 | 66 | 8.9 |
| `trees_ro` | 1e10 | 186.5, 449 | 0 | 186.5 | 15 | 168 | 233,000 | 232.5 | 72.5 |
| `a5_ro` | 1e9 | 171, 478 | 2 | 97 | 8 | 58 | 67,700 | 135 | 21.6 |
| `a5_ro` | 1e10 | 180, 496 | 2 | 119 | 9 | 66 | 590,000 | 589.5 | 204.2 |
| A1 | 1e9 | 137, 458 | 1 | 137 | 16 | 104 | 37,700 | 75 | 5.5 |
| A1 | 1e10 | 226, 500 | 12 | 226 | 17 | 179 | 218,000 | 217.5 | 44.7 |
| A4 | 1e9 | 217, 478 | 4 | 116 | 8 | 96 | 40,800 | 81 | 10.1 |
| A4 | 1e10 | 245.5, 496 | 9 | 119 | 8 | 94 | 415,000 | 414 | 118.3 |
| A5 | 1e9 | 136, 487 | 16 | 70.5 | 11 | 33 | 117,000 | 233 | 20.5 |
| A5 | 1e10 | 260.5, 499 | 39 | 108 | 13 | 56 | 693,000 | 692.5 | 155.4 |

- No run exceeds its budget. No test MSE is missing or non-finite.
- `a5_ro` evaluates programs that cost about half (1e9) to two fifths (1e10) of `trees_ro`'s per case, so it gets about 2.0 times the evaluations at 1e9 and 2.5 times at 1e10.
- The final models of `a5_ro` are not at the size cap: median expanded size 171 and 180, and 2 of 480 runs at 450 or more at each budget. This describes the final model only. It does not show how often the cap rejected offspring during a run, which the build review raised.
- The main runs took 307 CPU-hours (`trees_ro` 81, `a5_ro` 226); the plan estimated 304.

## 5. Against the predictions recorded in the plan (section 6)

- "The line stops": correct (22, 26 needed).
- "`a5_ro` wins 8 to 18 of 52": wrong on the low side. It won 22.
- "`trees_ro` lands close to A4, within a factor of 2 on most tasks": not met. It is within a factor of 2 on 24 of 48 tasks at 1e9 and 22 at 1e10, and A4 beats it on 34.
