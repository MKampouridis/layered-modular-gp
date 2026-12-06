# Progress

## 6 December 2026 (latest) — weather Stage 0 read: R0a carries A4, R0b FAIL; the weather line stops (Fable)

Decided by Claude (Fable) on Michael's delegation of 5 December ("let Fable decide on everything"). Stage 0 is complete (3,360 runs, all clean, about 453 CPU-hours against 1,300 allowed; `reports/weather-stage0/`). Rules R0a and R0b applied as written (`test.txt`, 5072244).

- **R0a.** A4 beats `a4_noread` on 33 of 48 tasks (24 needed); the reverse on 5, all at R = 4. A4 is carried and the reads are credited. Descriptive: `a4_noread` beats `trees_ro` on 15, `trees_ro` beats `a4_noread` on 25.
- **R0b: FAIL.** A4 beats A1 on 5 of 12 PMLB sets (6 needed) and loses on 0; its median test R² is above ridge on 9 of 12 (9 needed). The nearest non-win is 225_puma8NH, p = 0.106. The plan has no near-miss clause; the rule is not relaxed.
- **What follows, from the plan.** Stage 1 is not run. The NOAA data is not needed. No weather plan with another arm is proposed: `a4_noread` and `trees_ro` would have met R0b's marks (7 and 6 of 12 against A1, descriptive recount), but the carried arm was fixed by R0a before the sets were read, and choosing another now would be a retry of a failed rule.
- **Reading (descriptive).** The reads help on layered synthetic targets, more with depth (A4's wins by level: 5, 7, 9 and 12 of 12), and A4 beats `trees_ro` on 37 of 48 on the fresh instance (34 on instance 0). On the 12 real sets the reads add nothing (A4 beats `a4_noread` on 0, the reverse on 1); the readout does: each readout arm beats A1 on 5–7 sets and loses on none, and A4 has a higher median R² than LightGBM on 7 of 12. The recounts were Fable's, from the raw runs, and were re-derived by Claude (Opus): `reports/weather-stage0/recount.py` and `recount.txt`.
- **Predictions.** R0a "three in four": right. R0b "two in five, part (i) the hard one": right.
- **Next.** The screening write-up, now with Stage 0: a matched-compute attribution study (readout, not hierarchy; reads help only on layered targets). No method novelty is claimed. It waits on the MMTGP paper (does it have the no-reads ablation?). No new experiment is planned or approved.
- **To disclose in the write-up:** instance 1 used; the OpenBLAS fix; `a4_noread` tuned on 3 tasks, A4 on 4; the five cached sets chosen at G1; all 480 public runs record `git_dirty` True, because `git status --porcelain` counts the untracked file `Should` in the CERES checkout (the only entry in its `git status`; `lmgp/run/runner.py:155`).

## 5 December 2026 — Stage 0 reproduction check tripped; cause and decision (Fable)

- **Result.** A1 and A4 reproduced exactly at 9775d76. `trees_ro` (s000, 1e9) did not: it differed in the last digit from generation 0 and then drifted (evals 36,370 against 36,384; test MSE equal to 12 digits). Nothing else was submitted.
- **Cause (to be confirmed by one job).** CERES has two CPU classes: compute-0-36 to 0-41 (AVX2 only) and the rest (AVX-512). `env.sh` switches off numpy's CPU-specific code but not OpenBLAS's, which picks its kernels by CPU. The `trees_ro` original ran on compute-0-37 and the rerun on compute-0-34, across classes. A1 and A4 were rerun within one class, so their identity shows the code is unchanged but does not test this. Every arm uses BLAS (linear scaling's dot products, the readout's solve). The claim in `docs/CERES.md` that a run gives the same result on every node was wrong.
- **Decision.** One diagnostic: the same `trees_ro` run on an AVX-512 node with `OPENBLAS_CORETYPE=Haswell`, passed by `qsub -v` to the committed script. If it equals the original, `env.sh` sets that variable for all jobs (no change to `lmgp`), the run is repeated once through the committed `env.sh`, and Stage 0 proceeds as planned. If not, Stage 0 stays stopped and returns to Fable.
- **Outcome (2871967):** the diagnostic run equals the original exactly (evals 36,384, test MSE 1.3025615508150693e-05). Cause confirmed; `env.sh` now sets `OPENBLAS_CORETYPE=Haswell`.
- **Existing results stand, with this disclosure.** The screening and the readout controls (FAIL, 22 of 52) ran on both CPU classes (about a fifth of all job logs are from the AVX2-only nodes). Their runs are reproducible only on the same CPU class. The difference is last-digit rounding that does not depend on the arm and acts like a change of seed; no verdict is revisited and nothing is rerun. From the fix onward, runs made on the AVX-512 nodes before it (including the A1 and A4 originals) reproduce only with the variable unset.

## 5 December 2026 — Stage 0: open questions decided (Fable, on Michael's delegation: "let Fable decide on everything")

- **Start now.** Stage 0 is submitted as approved. Zhang et al.'s paper is read in parallel (PhD thesis or author copy if the journal text cannot be opened). Nothing in it changes a Stage 0 run: R0a is needed on our tasks and counter to choose the carried arm. It decides only whether the write-up calls 0a new or a controlled replication, and must be read before the Stage 0 write-up and the Stage 1 plan.
- **LightGBM** is installed in the project environment (lightgbm 4.7.0, with narwhals 2.30.0, on rag-server, 5 December). Baselines (ridge, LightGBM) run on rag-server. With it installed, all 345 tests pass (none skipped).
- **Population on the PMLB sets: 1,000 for every GP arm.** The plan was silent. The budget is per training case, so 1,000 keeps the number of generations near that of the 1e10 synthetic runs on which the arms were tuned; the budget rule would give 792–2,387. A choice, not a deviation.
- **Reproduction check first.** The first CERES element reruns one existing run each of A4, A1 and `trees_ro` (s000) into a scratch folder. Champion, validation and test error and units must be identical, or nothing else is submitted.
- **0b cost ceiling.** The twelve sets sum to 82.7 × 1e10 units per arm and seed (six sets at 8.5–18 ×), so 0b may cost about 650–800 CPU-hours, not the plan's 200–350. One run per arm on 197_cpu_act is timed first. 0b is submitted only if projected Stage 0 stays within the approved 1,300 CPU-hours; otherwise 0a continues and 0b returns to Fable. No set is dropped and no budget cut without that.
- **Disclosed.** Synthetic instance 1, until now reserved, is used by 0a; instance 2 remains unopened. `a4_noread` is tuned on the three synthetic tuning tasks (as `trees_ro` and `a5_ro` were); A4 keeps its screening tuning on four, the fourth being Even-5, where the readout does not exist.
- **Screening write-up** waits for R0a and is drafted after Stage 0 is read.
- The build (9d76595) was reviewed independently by Claude (Opus) before this: nothing blocking.

## 5 December 2026 — weather Stage 0 built

Built by Claude (Opus) from `docs/weather-a4-plan.md`, Stage 0 only:
- `a4_noread` (`lmgp/arms/a4_noread.py`): A4's class with a window of 0 and every tree reading the inputs. Macro crossover keeps A4's block of k // 2 trees (a window of 0 would divide by zero there); with that, A4 and `a4_noread` differ only in the reads (tested: identical draws with macro crossover off, identical macro children with A4's blocks).
- Tuning (`lmgp/run/a4_noread_tuning.py`, `configs/weather/stage0_tuning.yaml`, 300 runs): A4's own 20 tuning configurations without `window` and `input_trees`, on the three synthetic tuning tasks, seeds 100–104, 1e10.
- `scripts/make_weather_stage0.py`: modes `tuning`, `tuned`, `fetch`, `write` (0a 2,880 runs on instance 1 with seeds 10–19; the 960-run k = 20 batch only if the tuned k is not 20; 0b 480 runs), `baselines` (ridge and LightGBM, chosen on validation) and `test` (R0a and R0b as written; INCOMPLETE on any missing run or ridge fit).
- Choices the plan left open, for review: 0b uses seed indices 10–19 (G1 used 0–9 on the five cached sets); 0b budget = 1e10 / 256 units per training case, population 1000 (that of 1e10 on the synthetic tasks) rather than the budget rule's larger populations; LightGBM is chosen on validation from 5 × 3 × 2 settings and needs `lightgbm` installed (not yet in the venv).
- The seven new PMLB sets were fetched into `data/pmlb` on rag-server (git-ignored). CERES needs `make_weather_stage0.py fetch` once on the login node.
- 345 tests pass (302 existing, unedited; 43 new). Existing arms, configs and `counter.py` are unchanged.
- Step 0 (MMTGP's own paper): the full text could not be opened (closed access; the authors' PDF host did not answer). Search-engine extracts of the text say the modular representation outperforms plain multi-tree GP (MTGP), with the gain credited to the modular representation. So the paper probably has a reads/no-reads comparison; whether it matches depth, k and tuning as 0a does is unknown. To be checked in the full text before any write-up claims 0a as new.

## 5 December 2026 (later) — weather-derivatives plan approved (Stage 0)

`docs/weather-a4-plan.md` (written by Claude (Fable)) is approved by Michael as written, with the proposal on each of its eleven points. Stage 0 only: `a4_noread` against A4 and `trees_ro` on a fresh synthetic instance (rule R0a), then the carried arm on twelve PMLB sets with ridge and LightGBM (rule R0b, which decides whether Stage 1 is proposed for a second yes). Built by Claude (Opus), reviewed, then CERES with test elements first. Stage 1 (temperature) waits for R0b, Michael's second yes and the 2026 paper's NOAA data. Before the build, check whether MMTGP's own paper already has the no-reads ablation (plan, section 5).

## 5 December 2026 — readout controls: FAIL (22 of 52); the hierarchy line stops

Approved by Michael on 5 December 2026, as Claude (Fable) worded it.

The readout-controls campaign is complete (600 tuning runs and 1,920 main runs, all present; `reports/wp2-readout-controls/`). The rule of 4 December was applied as written (`rule.txt`): A5 with the readout beats independent trees with the readout on 22 of 52 tasks (20 of 48 regression, 2 of 4 Boolean); 26 were needed. FAIL. The reverse holds on 13 of 52. Neither of the plan's triggers applies: the regression count is not 24 or 25, and `trees_ro` improves on A1 (41 of 48 regression tasks).

What follows from the 4 December decision:
- The hierarchy line stops. G2b is not planned. Stage 3 stays dropped.
- The screening is written up, with these controls as its evidence on the readout.

Descriptive, not part of the rule (`summary.md`, Claude (Fable)):
- The readout helps both parents: `trees_ro` beats A1 on 41 of 48 regression tasks (median error 0.44 of A1's at 1e9, 0.32 at 1e10); `a5_ro` beats A5 on 36 of 48.
- With the readout on both sides the budgets differ: at 1e9 `trees_ro` beats `a5_ro` on 11 tasks and loses on 6; at 1e10 `a5_ro` wins 17 and loses 1 (median error 0.76 of `trees_ro`'s). `a5_ro` wins most where the target has least reuse (R = 1: 8 to 0; R = 4: 3 to 6).
- The readout does not account for all of A4's lead. A4 beats `trees_ro` on 34 of 48 tasks, with about half its error, and on every level above L = 1. The write-up should say that the readout explains a large part of the gain, and that A4 keeps an advantage the controls do not isolate (k, tree depth and tuning also differ).
- Predictions (plan, section 6): "the line stops" was right; "`a5_ro` wins 8 to 18" was too low (22); "`trees_ro` lands within a factor of 2 of A4 on most tasks" was not met (24 and 22 of 48).
- The main runs took 307 CPU-hours (estimate 304).

Next: the screening write-up. No new experiment without a written plan and Michael's yes.

## 4 December 2026 (later still) — readout controls built and reviewed

Built by Claude (Opus) from `docs/readout-controls-plan.md`: `FeatureReadoutGraph` in `lmgp/core/graph.py`, the arms `trees_ro` and `a5_ro` (`lmgp/arms/readout_controls.py`), `lmgp/run/readout_tuning.py`, `configs/wp2/readout_tuning.yaml`, `scripts/make_readout_controls.py` and 56 new tests; `runner.py` only learns the two arm names. All 302 tests pass (the 246 existing ones unedited); the screening configs and `counter.py` are unchanged; dry counts give 600 tuning runs and 1,920 main runs, each once; the rule's test on the screening table reproduces A5 against A1, 19 of 52.

An independent review (Opus, which had not read the plan) found nothing serious: the charge equals A4's for the same structure, the readout is fitted on training data only, and the arms differ only as intended. Points for the reading of the result, not bugs:
- The equal caps in expanded nodes bind much harder on `a5_ro`: a level-4 module read by many trees counts in full inside each, and the readout adds about 4 to the depth at k = 20. In a short check `a5_ro`'s mean expanded size was 364 (maximum 499) against 130–160 for `trees_ro`, and fewer of its offspring were distinct. A loss by `a5_ro` may partly reflect the cap. Tuning k from {4, 8, 12, 20} partly offsets this.
- On the Boolean tasks the rule uses the screening's A5 and A1 runs, so their contribution is fixed at 2 (11-mux, parity-6), as the plan says.

Not new, noted by the builder: the same screening run gives slightly different results on CERES and on this server (A1, seed 0, 1e8: 25 generations there, 26 here), on clean main as well. Every run of a comparison runs on CERES, so comparisons are unaffected, but results reproduce exactly only on the same machine.

## 4 December 2026 (later) — readout-controls plan approved

Michael approved `docs/readout-controls-plan.md` (written by Claude (Fable)) as written, with the first option on every point: arms `trees_ro` and `a5_ro` under A4's ridge readout; independent trees capped only by the shared caps; both arms tuned (600 runs on the three synthetic tuning tasks); k tuned per arm from {4, 8, 12, 20}; the Boolean tasks count from the existing A1 and A5 runs, so 24 of the 48 regression tasks decide (the same threshold as 26 of 52); seeds 0–9, budgets 1e9 and 1e10; about 480 CPU-hours (up to 700); the compute counter unchanged. The rule of the entry below is unchanged. Built by Opus, reviewed, then submitted.

## 4 December 2026 — after G2: one deciding experiment, then stop or G2b

Decided by Michael on the advice of Claude (Fable), after a review of the three projects (~/code/GP_REVIEW_2026-12-04.md). The screening is complete (18,720 of 18,720 runs; G2 FAIL, 10 of 52).

- What the screening shows beyond the gate: tree GP (A1) has not plateaued (its error still falls about 1.7–2 times per tenfold compute up to 1e11); A5's median error relative to A1 is about 0.85 at 1e9, 1e10 and 1e11, with no scaling advantage; on parity-8 A2 (ADFs) solves 9–10 of 10 runs from 1e9 and A5 none at any budget. The one large effect is A4 (44 of 52), probably its least-squares readout on targets that are sums. The prediction "G2 passes" was wrong.
- Deciding experiment: the two readout controls (independent trees with A4's readout; A5 with A4's readout) on the existing screening tasks at 1e9 and 1e10 only (about 2,080 runs, about 350 CPU-hours, a few days' build). Rule, fixed now: G2b runs only if A5 with the readout beats independent trees with the readout, by G2's test at one or both budgets, on at least 26 of 52 tasks. Otherwise the hierarchy line stops and the screening is written up (nine representations at matched compute: no plateau, and the readout rather than hierarchy explains the gain).
- G2b does not run by default: its targets are built so that the tree form exceeds the cap, so a win over tree GP is close to true by construction; it would count only against CGP and size-lifted tree GP.
- Stage 3 (finance) is dropped whichever way the controls fall.
- The readout controls need a written plan (Fable) and Michael's yes before any build.
- Prediction (Fable): the line stops, about four chances in five.

## 3 December 2026 — decisions taken before the screening was read

Decided by Claude (Fable 5.2) under Michael's delegation, after a review of the three projects. Recorded before any result of the WP2 screening was read.

- G2 is applied exactly as written (docs/wp2-design.md section 6). The seven long A6 runs are left to finish, and no run is dropped from any analysis.
- G2 on these tasks cannot settle the reuse claim. The 16 screening functions need at most about 135 tree nodes (cap 500), and only 13 of their 60 intermediate results are read more than once. A5 and A6 modules take no arguments, so they cannot share the tasks' repeated sub-functions. G2 therefore measures modular search on small layered targets.
- A second screening, G2b, is the go/no-go for the reuse and scaling claims: the same test and arm rule, on new tasks in which each intermediate result feeds several higher units, so that the tree form passes 500 nodes while the shared form stays small. Half of the new targets are not sums.
- [flag: fairness] From G2b on there are two size regimes. Main: every arm is capped on stored size, and tree GP is also run at the modular arms' expanded size (A1-size). The expanded-size cap is kept as the conservative regime and reported alongside.
- From G2b on: two readout controls (independent trees with A4's readout; A5 with A4's readout), at least three function instances per cell with the instance as the unit of analysis, and seeds the screening did not use.
- Predictions: G2 passes (about two chances in three); A4 has the lowest error on most tasks whose target is a sum; A5's gain over A1 is unrelated to how much sharing a target contains.
- Summary tables and report text are committed under reports/<campaign>/ from now on. Run records and data are not.

Correction, 3 December: the seven A6 runs were not running. The CERES queue was empty and their locks were last touched on 14 November 04:07. Michael is resubmitting them. G2 does not use them. No run is dropped: analyses that include A6 or A6-inputs wait for them.

G2 read on 3 December from reports/wp2-screening/g2.txt: FAIL. A5 beats A1 at two or more budgets on 10 of 52 tasks; the gate needed 26. The prediction recorded above (a pass) was wrong. Exploratory, from the same runs: by the same test A4 beats A1 on 44 of 52 tasks, with a median error about 8 times lower from 1e9 up, at R = 1 as much as at R >= 2; A6-inputs wins 15 tasks and A6 12; A1's error falls 1.7 to 2 times per tenfold compute up to 1e11, with no plateau; on parity A2 dominates (parity-8: 9 of 10 solved at 1e9, A5 none at any budget). Next, exploratory and chosen after seeing these results: the two readout controls on the existing tasks, before G2b.

Rule change (Michael, 3 December): Claude submits and monitors CERES jobs for this project, within the limits in ~/code/GP_STATUS.md. This replaces "Michael submits all jobs".

## 11 November 2026 — SRBench G1 check done (G1 re-run closed); tuning complete; screening ready

**SRBench sanity check, A1 (CERES, commit `af8ec83`, job 2869804).** 50 runs, clean logs: 10 per dataset, pop 1000 × 500 generations = 500k evaluations (SRBench's cap). Values are median test R², against the medians of the published SRBench black-box results. Results are in `results/g1_srbench/`.

| Dataset | lmgp A1 | IQR | gplearn | EPLEX | AFP | Operon | Linear |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1027_ESL | 0.847 | 0.019 | 0.815 | 0.857 | 0.831 | 0.858 | 0.872 |
| 227_cpu_small | 0.958 | 0.009 | 0.526 | 0.954 | 0.930 | 0.972 | 0.709 |
| 230_machine_cpu | 0.787 | 0.256 | 0.716 | 0.815 | 0.832 | 0.685 | 0.802 |
| 556_analcatdata_apnea2 | 0.843 | 0.105 | −0.075 | 0.882 | 0.907 | 0.857 | −0.001 |
| 561_cpu | 0.965 | 0.055 | 0.928 | 0.927 | 0.937 | 0.993 | 0.856 |

- A1 lands among the published GP methods on all five datasets: above gplearn everywhere and within 0.07 of EPLEX and AFP. ✔ The medians moved by at most 0.008 from the 2 November laptop runs (old code).
- Median model size is 135–384 expanded nodes. The slowest dataset, `227_cpu_small`, takes a median of 1.3 h per run.
- **This closes the G1 re-run on the final code**: Boolean known results, the growing ADF advantage (even-4 to even-6), SRBench, pilot timings and the portability check all hold.

**Tuning campaign: complete (job 2869808, commit `af8ec83`).** All 3,600 runs at budget 1e10 finished: 9 arms × 20 configurations × 4 tuning tasks × 5 seeds, with clean logs, one commit, no budget overshoot and 764 CPU-h. Results are in `results/tuning/`; the chosen configurations are in `configs/wp2/tuned.yaml`, and the full ranking in `configs/wp2/tuning_ranks.csv`.

Chosen configuration per arm, with its medians over the 5 tuning seeds (test MSE on the three synthetic tuning tasks; even-5: runs solved and median units to solution):

| Arm | Config | comp L2 R2 | comp L3 R3 | comp L4 R2 | even-5 |
| --- | --- | --- | --- | --- | --- |
| A1 | 3 | 0.0431 | 0.6881 | 0.1274 | 5/5, 2.7e8 |
| A2 | 9 | 0.0681 | 0.6539 | 0.1436 | 5/5, 1.5e7 |
| A3 | 12 | 0.0172 | 0.3999 | 0.0898 | 5/5, 7.9e7 |
| A3-lb1 | 18 | 0.1995 | 0.5073 | 0.1087 | 5/5, 8.6e7 |
| A3-lbmax | 2 | 0.3132 | 0.4895 | 0.2081 | 5/5, 5.4e8 |
| A4 | 4 | 0.0002 | 0.0003 | 0.0107 | 5/5, 6.8e7 |
| A5 | 12 | 0.0008 | 0.1335 | 0.0801 | 5/5, 2.6e7 |
| A6 | 2 | 0.3124 | 0.4495 | 0.0896 | 5/5, 7.1e7 |
| A6-inputs | 0 | 0.1999 | 0.4331 | 0.0623 | 5/5, 9.4e7 |

- **G2 arm: A5.** The tuned A5 beats the tuned A6 on 3 of the 4 tuning tasks, so the G2 test compares A5 with A1. This was fixed before any screening run.
- These are tuning tasks with 5 seeds, used only to choose configurations. They are not evidence for or against any hypothesis; the screening tasks and seeds are separate.
- Worth watching in the screening: A4 is far ahead on the synthetic tuning tasks. Its ridge readout over 20 trees fits these targets very well.
- Slow runs: in a few configurations (A5, A3-lb1, A3-lbmax, A6-inputs) the population collapses to programs of about 6 nodes on even-5, so 1e10 units buy 51 million evaluations and Python overhead sets the time (2–8 h, against a median of under a minute). They all fail to solve even-5 and were rejected by the tuning. None of the chosen configurations does this on even-5.

**Screening campaign: written, ready to submit** (`configs/wp2/screening.yaml`, 18,720 runs).
- 9 arms × 52 tasks × 4 budgets (1e8 to 1e11) × 10 seeds (indices 0–9). The tasks are 48 synthetic (L 1–4 × R 1–4 × three noise levels), even-6 to even-8 parity and the 11-multiplexer.
- Estimate from the tuning speeds: about 18,000 CPU-h, of which 16,200 are the 1e11 runs. With 240 slots that is 3 to 4 days.
- CERES allows 60 running elements per array and about 250 per user, so it is submitted as four interleaved arrays (`-t 1-18720:4`, `2-18720:4`, …). Interleaving spreads the arms and budgets evenly over the four.

**Next**
1. Michael: `git pull` on CERES and submit the four screening arrays (commands in the hand-over message; the general form is in `docs/CERES.md` §3).
2. When they finish: collect, rsync, `make_screening.py g2 --results results/screening`. **Ask Michael at the G2 gate.**

## 10 November 2026 (later) — even-6 G1 batch done; portability check passes

**Even-6 parity (CERES, commit `af8ec83`, 60 runs, job 2869803).** Same settings as the other Boolean G1 cells: 30 runs per arm, pop 500, at most 100 generations, lexicase. All 60 finished with clean logs, in about 10 minutes. Results are in `results/g1_parity6/`.

| Task | Arm | Solved | Effort (units) [95% CI] | Effort (individuals) | Median solution size |
| --- | --- | --- | --- | --- | --- |
| even-6 | A1 | 0/30 | not defined (no run solved it) | – | – |
| even-6 | A2 | 23/30 | 3.90e8 [2.44e8, 6.27e8] | 1.28e5 | 305 |

- **The ADF advantage grows with parity order**, as in Koza (1994): the same effort on even-4, 23× less on even-5, and on even-6 A1 solves nothing in 100 generations while A2 solves 23 of 30. ✔
- A1's unsolved runs used a median of 6.2e8 units each, so A1's effort is above the 1.9e10 units the 30 runs spent in total.

**Portability check: passes.** Three even-6 runs (A1 seed 0, A2 seeds 0 and 1) were re-run on rag-server and compared with CERES. Units, evaluations, generations, solution generation and the final model are identical. CERES is 1.1–1.6× faster per run.

**SRBench G1 check (job 2869804, 50 runs).** 30 of 50 done at 16:40, with clean logs. The 20 still running are mostly `227_cpu_small` (10), the largest dataset; from the pilot speed they should finish around midnight. The table will be added here when they do.

**Next**
1. When SRBench finishes: collect, rsync, add the table. That closes the G1 re-run.
2. Michael: submit the tuning campaign (`configs/wp2/tuning.yaml`, 3,600 runs). It does not depend on the SRBench check. CERES is already on the right commit (`af8ec83`); do not `git pull` there while SRBench is running.
3. Then `make_tuning.py report`, `make_screening.py write`, the screening and the G2 test. Ask Michael at the G2 gate.

## 10 November 2026 — CERES pilot results; rag-server reaches CERES

**CERES access from rag-server.** The SSH gateway `sshgw` refuses connections from rag-server, so the server uses the GlobalProtect VPN through `openconnect`. Login is Microsoft single sign-on: the gateway's login cookie is obtained in a browser on the Mac, then passed to openconnect (steps in `docs/CERES.md`). Only university addresses go through the tunnel. `ssh ceres` then works directly, and one password login is shared for 8 hours (CERES accepts no SSH keys).

**Pilot (CERES, commit `091094b`, Xeon Gold 6152).** All 40 elements finished, with empty error logs. The even-6 and SRBench G1 batches have not been submitted yet. Results are in `results/pilot_ceres/` (`pilot_estimate.txt`). Mean hours per run (* = extrapolated):

| task | 1e8 | 1e9 | 1e10 | 1e11 | 1e12* |
| --- | --- | --- | --- | --- | --- |
| comp L2 R2 | 0.002 | 0.020 | 0.22 | 1.29 | 12.9 |
| comp L4 R4 | 0.002 | 0.015 | 0.15 | 1.41 | 14.1 |
| 11-mux | 0.001 | 0.005 | 0.06 | 0.39 | 3.9 |
| even-6 | 0.005 | 0.054 | 0.94 | 5.12 | 51.2 |
| SRBench 227 cpu_small | 0.006 | 0.022 | 0.14 | 0.80 | 8.0 |

- **Full Stage 1+2 at five budgets (1e8–1e12): 331,301 CPU-h.** Without 1e12: **34,738 CPU-h.** With about 250 slots that is roughly 6 days of cluster time, against about 55 days with 1e12.
- **Median speed:** A1 20.6M units/s, A2 16.4M units/s. On CERES A2 is only 1.26× slower per unit, not the 10× seen on the laptop, so **no Numba** for now.
- **Decision on 1e12:** it costs 90% of the total. It is kept only as a targeted extension for the cells where the scaling curves have not flattened by 1e11; this is to be confirmed with Michael before Stage 1 scaling (a later gate). Screening keeps 1e11.

## 5 November 2026 — project moved to rag-server

The working copy now lives on `rag-server` at `~/code/layered-modular-gp`, not on the Macs. It was cloned at `091094b`. The `.venv` is Python 3.12.14 (the Mac had 3.12.16), with the same package versions (numpy 2.5.4, pandas 3.1.0, scipy 1.18.1, pyarrow 26.0.0). All 246 tests pass there. `results/` and `data/` were copied with rsync, 2,320 files with matching counts, and so was Claude's project memory. CERES results should now be rsynced straight to the server. The Box hand-over (`scripts/handover.py`) is retired.

## 3 November 2026 (MacBook Pro, later) — pre-CERES code review: findings fixed

**Why.** The WP2 independent review had missed the size-cap hole found earlier today (below), so before any CERES campaign the code was reviewed again. Three reviews ran:
- two independent Claude agents: one on the counter and caps across all arms, one on the runner, CERES scripts and campaign statistics. Neither was told about the earlier finding;
- ChatGPT, given the same brief by Michael;
- my own 400-generation drift check of all 11 arms on even-6 and comp L3 R2. It tracked size, cost and time per generation, and compared charged cost with the reference interpreter on sampled programs. It found no drift and no mismatches.

**Findings and decisions.** Every finding was reproduced before fixing. Commits `14469e2` (counter and caps) and the campaign commit that follows it.

| # | Finding | Found by | Decision |
| --- | --- | --- | --- |
| 1 | A2 executed and charged ADF arguments the body never reads, on every call, so its cost was unbounded. A valid program cost 12,991 units per case at expanded size 127. In real runs, 15–19% of A2's units bought nothing. | counter agent | **[flag: counter change]** Dead code is neither executed nor charged, in every arm: unread ADF arguments (A2), like inactive modules (A3–A6). Cost per case ≤ expanded size now holds for every arm (property-tested). The reference interpreter is now call-by-need, an independent mechanism from the evaluator's static masks. |
| 2 | The functional-size check (added earlier today) counted A2's dead code, while inactive CGP nodes and modules were free. | counter agent, ChatGPT | **[flag: fairness]** Caps measure live code only, in every arm: expanded size ≤ 500 and depth ≤ 17. The functional-size check is removed. A2's stored size (dead code included) is capped at 1,000 nodes, an engineering bound on genotype length; the graph arms' storage is bounded by construction. |
| 3 | A4's readout charge left out the k − 1 weight constants. | counter agent | **[flag]** The readout is charged 3(k − 1), since constants cost 1 everywhere. A4 was being undercharged by about 24%. |
| 4 | A4's depth ignored the readout's sum. | counter agent, ChatGPT | The depth is that of the shallowest equivalent tree, less linear scaling's two uncounted levels. |
| 5 | A4 is charged for zero-weight readout columns. | ChatGPT | Kept: the readout is part of A4's fixed representation, as a constant subtree is part of an A1 program. Documented. |
| 6 | A5-copy's 64-module limit per level rejected legal programs. | ChatGPT | The limit is now 500, which can never bind. |
| 7 | Even-5 parity was both a tuning task and a screening task. | runner agent, ChatGPT | **[flag]** Screening uses even-6 to even-8 plus 11-mux. Even-5 stays as a tuning task. |
| 8 | Missing runs were silently skipped. The G2 test could PASS on 1 of 53 tasks. | runner agent, ChatGPT | The tuning report writes nothing, and the G2 test gives no verdict (INCOMPLETE), unless every planned run is present. The G2 denominator is all planned tasks. |
| 9 | 950 of the 3,600 tuning runs were exact duplicates. The CGP arms had 1–9 distinct configurations, not 20. | runner agent, ChatGPT | **[flag]** CGP tunes its grid: A3 its rows, columns and levels-back; A3-lb1 and A3-lbmax their rows. `n_const` is not tuned. Every arm gets 20 configurations that are distinct in the settings actually used. This also fixes a latent bug: the CGP variant settings overrode tuned parameters. |
| 10 | A half-written `final.parquet` counted as done; resubmitting could run the same run twice. | runner agent | Outputs are written atomically, with `final.parquet` last. A `RUNNING` heartbeat lock makes jobs skip live runs and take over dead ones. |
| 11 | The git commit was recorded at the end of a run; `logs/` was not ignored; tuning had no checkpoints. | runner agent | Versions are captured at the start, and `git_commit` is a column of `final.parquet`. `logs/` is ignored. Tuning checkpoints every 25 generations. |
| 12 | No implemented rule picked A5 or A6 for G2. | runner agent | The tuned A5 and A6 are compared per tuning task; the arm better on more tasks wins, and a tie goes to A5. The result is written to `tuned.yaml` as `g2_arm`. |
| 13 | Two docstrings misstated the counter. | counter agent | Corrected. |

Reviewed and found sound (by at least two reviewers):
- the budget is never exceeded;
- checkpoint/resume is exact for all arms;
- runs are byte-identical across hash seeds;
- the tuning (100–104) and screening (0–29) seed indices don't overlap;
- run IDs are unique;
- the SGE index mapping is correct;
- there is no train/validation/test leakage;
- the Mann–Whitney direction and Holm correction are correct;
- validation is never charged;
- cached modules are charged once;
- A5-copy's cost equals its expanded size.

**Antigravity's review** (commit `f85d210`) arrived after the fixes above. Five of its 11 findings were already fixed: A2's dead arguments, even-5, A5-copy, CGP tuning duplicates with the A5/A6 rule, and A4's readout. Six were new; each was checked and fixed:

| # | Finding | Decision |
| --- | --- | --- |
| 14 | **The G2 test could not detect wins on Boolean tasks.** Runs stop at a solution with error 0, so once A1 solved half its runs no arm could beat it, however little compute it needed. | **[flag]** The G2 score on Boolean tasks is units to solution ÷ budget for a solved run, and 1 + final error for an unsolved one. Any solved run beats any unsolved one; solved runs are ordered by compute used. Regression still uses test MSE. |
| 15 | **Many offspring changed only dead code.** Measured on 40-generation runs: A2 29–34%, A4 23–47%, A6 25–34%, A5 9–21%, against A1 2–6% and A3 0% (CGP's mutation guarantees an active change). | **[flag: fairness]** One rule for every arm: an offspring identical to a parent in active code is retried like an invalid one. No-ops are now 0–6% for every arm (the remainder are parent copies after 10 failed tries). |
| 16 | `mse()` ranked NaN/Inf predictions better than finite ones with MSE above 1e30, which could corrupt champion selection. | `mse()` caps per-case error exactly as the fitness does, so non-finite is always worst. |
| 17 | CGP charged a constant once per program (as a cached module), where every other arm pays per read. | **[flag: counter]** CGP constants are ERC leaves, charged 1 per read. |
| 18 | A4's tuning space was broken: `n_trees` varied with the input and window sizes fixed at 10, so 10 trees had no second layer and 30 trees almost never initialised within the cap. | `n_trees` ∈ {10, 14, 20, 24}, with half the trees reading the inputs and a window of half the trees (the published proportions). Hierarchical initialisation falls back from "full" to "grow" before accepting a duplicate. |
| 19 | Minor: inlined sizes were computed for inactive CGP nodes (wasted time); screening had no checkpoints; the generation count was off by one at the budget boundary. | All fixed. |

Not changed:
- A3-lb1 and A3-lbmax are limited to depth 6 by their 6 columns. That is the ablation's documented design, not a bug.
- A4's readout is not covered by the reference interpreter; it has its own test.
- `encapsulate` often yields a structural rather than a functional change. With rule 15, its true no-ops are now retried, and its rate is tuned.

**ChatGPT's re-review** of `7b85581..a642c03` (Antigravity was out of usage). It confirmed every earlier finding fixed or justifiably kept, and the new mechanisms sound: the dead-argument masks against the call-by-need interpreter, cost ≤ expanded size, the shared offspring rule in every arm, CGP constants, the A4 readout, the Boolean G2 score, atomic writes and SGE indexing. It found three new defects, all fixed (commit after `5666744`):
- **Taking over a stale lock was not exclusive**: two workers could both win it, and either could delete the other's lock. Now the lock holds a unique owner token; a takeover is an atomic replace confirmed by reading it back; each heartbeat checks the token, and a displaced owner stops; only the owner removes the lock. Temporary file names are unique per writer. Tested with two threads racing (20 of 20 runs: one winner).
- **A queued worker could rerun a run that another job finished after the batch's initial check.** The completion check now happens again once the lock is held.
- **`--allow-partial` reports crashed when no results existed yet.** Fixed (minor).

A 150-generation drift check of all 11 arms after these changes: cost ≤ expanded size everywhere, no reference mismatches, no growth, and time per generation similar or lower. 243 tests pass.

**G1 after these changes.** A1 is unchanged: every A1 node is live. Finding 15 changes A1's search too, so both arms were re-run on the Boolean tasks (code `f85d210`; table below). **ADFs cut even-5 effort by 23×** (1.33e8 against 3.09e9 units; 10× in individuals), and A2 now solves even-5 in 30 of 30 runs (A1: 16 of 30). The G1 known-result criterion holds. The SRBench check (A1) will be re-run on CERES.

**Next**
1. Michael: CERES setup, then the pilot array (`docs/CERES.md` §1–2). It measures speed only, so it can start now. Then the portability check (§ "Portability check").
2. The even-6 G1 batch (`configs/g1/parity6.yaml`, 60 runs) and the SRBench G1 check (`configs/g1/srbench.yaml`) on CERES, as the first real batches through the pipeline.
3. ~~Re-review of the changes since `7b85581`~~: done (ChatGPT, above).
4. From the pilot timings: decide whether screening keeps the 1e11 budget, and whether A2 needs Numba (its cheap programs make wall time per unit about 10× A1's).
5. The tuning campaign (`configs/wp2/tuning.yaml`, regenerated: 3,600 runs, 20 distinct configurations per arm, checkpointed), then `make_tuning.py report`, `make_screening.py write`, the screening, and the G2 test. Ask Michael at the G2 gate.

## 3 November 2026 (MacBook Pro) — slow A2 run diagnosed: a hole in the size cap

*Partly superseded by the review above: the functional-size check described here was replaced by the dead-code rule and A2's stored-size bound.*

### What changed
- **Size cap now also bounds functional size [flag: fairness-relevant, decided].** Every arm's offspring must satisfy expanded size ≤ 500, depth ≤ 17 **and functional size ≤ 500**. Functional size is the number of stored nodes, not counting the nodes that only pass a value on (ADF CALL and ARG nodes, and module REFs). Commit `c4bee68`.
  - *Why.* The expanded size inlines the program, so it leaves out (a) an ADF argument the body never reads and (b) an ADF that is never called. Under by-value semantics, (a) is still executed and charged. The cap therefore never saw this code, and A2 used it as an unbounded bloat reservoir. On even-6, one program had expanded size 443 and stored 4,397 nodes, and cost 5,077 units per case (`ADF1 := and(ARG1, ARG1)` with huge subtrees in its unused third argument). Population stored size reached 23k nodes, and time per generation kept rising. **This is why the A2 even-6 1e10 pilot run never finished.**
  - *Why it is neutral.* For A1, functional size equals expanded size. For A3–A6 it never exceeds expanded size, because every active module is read at least once (tested). For A2 without hidden code it is also at most the expanded size (tested). So the check only binds on hidden code. A raw stored-size cap was rejected, because it would charge the pass-through nodes that the counter treats as free and would slightly penalise legitimate modular programs. Koza also bounded ADF programs by their stored size.
  - The counter is unchanged. A1 is unchanged (same results, same random streams). A2's G1 numbers are re-run below.
- **Faster inlined size and depth** (commit `ad80cc9`): an exact integer fast path for the result-producing branch. These pure-Python passes had been about 40% of A2's run time, more than evaluation itself. The results matched the previous code on 13,500 bred programs, and a seeded run reproduces its trajectory exactly.

### After the fix (A2, even-6, seed 0, laptop)
- 1e10 run: functional size is capped. Stored size, counting pass-through nodes, levels off at about 1,100. Time per generation is flat.
- A2's evolved programs are cheap (about 34 units per case), so 1e10 means about 4.6M evaluations. Python's per-evaluation overhead, not the counter, sets wall time. *(Full-run time: see below.)*

### G1 Boolean, A1 and A2 re-run (final code after all three reviews, `f85d210`)
Same settings as on 2 November: 30 runs per cell, pop 500, at most 100 generations, lexicase. Earlier runs are kept in `results/g1_old_counter/`, `results/g1_superseded_cap/` and `results/g1_superseded_noop/`.

| Task | Arm | Solved | Effort (units) [95% CI] | Effort (individuals) | Median solution size |
| --- | --- | --- | --- | --- | --- |
| 6-mux | A1 | 30/30 | 1.73e7 [9.94e6, 1.73e7] | 4.5e3 | 33 |
| 6-mux | A2 | 30/30 | 4.26e7 [2.13e7, 5.57e7] | 9.5e3 | 92 |
| even-4 | A1 | 30/30 | 3.85e7 [1.93e7, 4.09e7] | 2.2e4 | 204 |
| even-4 | A2 | 30/30 | 3.38e7 [1.59e7, 3.46e7] | 2.3e4 | 280 |
| even-5 | A1 | 16/30 | 3.09e9 [2.10e9, 5.29e9] | 3.46e5 | 442 |
| even-5 | A2 | 30/30 | **1.33e8** [6.65e7, 1.47e8] | 3.35e4 | 290 |

- **ADFs reduce effort on even-5 parity by 23× in units** and 10× in individuals, with CIs far apart. ✔
- On even-4 the two arms are now level (CIs overlap). On 6-mux, A2 costs 2.5× A1: the task is too easy for ADFs to pay off. The advantage grows with problem size, as Koza (1994) reports.
- History of the even-5 ratio: 6.8× under the old counter, 11.6× after the first cap fix, 12.1× after the dead-argument rule, and 23× after the no-op offspring rule. Most of the last jump comes from A2 no longer spending about 30% of its offspring on dead-code changes.

## 3 November 2026 — G1 self-certified (gate waived); WP2 built; hand-over to the MacBook Pro

**Hand-over state (read this first on the Pro).** All local runs on the Air were stopped at 07:40. Nothing is running. Code and docs are in git; `results/`, `data/` and Claude's project memory travel through Box with `scripts/handover.py` (see CLAUDE.md).

### What changed since 2 November
- **G1 gate waived by Michael**; G1 is self-certified on the criteria below. WP2 has started.
- **Compute counter revised [flag].** One unit per node of the equivalent inlined tree that is actually executed, per case. Nodes that only pass a value on cost 0: A2's call and ARG nodes, and A3–A6's module REFs. ADF arguments are still passed by value, and a cached module output is charged once per evaluation. The independent review found that the old rule charged the modular arms 20–50% more than A1 for the same function, by a different amount per arm. A1 is unaffected; **A2's G1 Boolean numbers below were obtained under the old rule and must be re-run.**
- **WP2 arms built** (`lmgp/core/graph.py`, `lmgp/arms/{hier,a4_mmtgp,a3_cgp}.py`): A3, A3-lb1, A3-lbmax, A4, A5, A6, A6-inputs, A5-copy, A5-frozen. The design and every decision are in `docs/wp2-design.md`. An independent review was done and its findings fixed (commit `a11a70f`).
- **Tuning and screening campaigns** generated: `configs/wp2/tuning.yaml` (3,600 runs, 20 configurations × 9 arms × 4 tuning tasks × 5 seeds at 1e10), and `scripts/make_screening.py` (screening batch and the G2 test).
- **CERES resolved**: SGE, set up as in llm-primitives-stgp. Scripts are in `scripts/ceres/`, and the instructions and commands are in `docs/CERES.md`.
- 225 tests pass, including the hand-over tests.

### Pilot (laptop, old counter, indicative only)
Wall seconds per run (one seed; Boolean runs do not stop at a solution):

| Task | A1 1e8 / 1e9 / 1e10 | A2 1e8 / 1e9 / 1e10 |
| --- | --- | --- |
| comp L2 R2 | 2.5 / 28.7 / 179 | 3.4 / 20.7 / 241 |
| comp L4 R4 | 2.7 / 20.9 / 156 | 2.8 / 23.9 / 188 |
| even-6 | 5.6 / 48.8 / 480 | 6.1 / 35.5 / **not finished** |
| 11-mux | 0.7 / 5.1 / 34.5 | 1.7 / 6.1 / 44.2 |
| SRBench 227_cpu_small | 8.3 / 46.4 / 179 | 6.6 / 24.2 / 140 |

**Open problem: A2 on even-6 at 1e10** *(solved later the same day: see the MacBook Pro entry above).* The run had not finished after 7.3 hours; about 6 minutes was expected. A trace under the new counter (`scripts/trace_run.py`) shows:
- A2 runs at about 900 evaluations/s and 2.3e6 units/s, and gets slower as it goes.
- The population solves the task by generation 130 and keeps running to the budget, with mean expanded size about 325.
- That projects to more than 1.2 h per run. A1 runs at 2.1e7 units/s.

So under the new counter, A2 does far more evaluations per unit, because its call and ARG nodes no longer cost anything. Python's per-evaluation overhead then dominates. Why the old-counter run took over 7 hours is still unexplained. **First job on the Pro:** run `trace_run.py` to completion, profile it, and decide whether evaluation needs Numba (allowed when profiling shows the need). The pilot should then be repeated on CERES, not the laptop.

### Next steps, in order (superseded: see "Next" at the top)
1. Diagnose the slow A2 even-6 run (above).
2. Re-run A2's G1 Boolean cells under the new counter: `mkdir -p results/g1_old_counter && mv results/g1/a2__parity4* results/g1/a2__parity5* results/g1/a2__mux6* results/g1_old_counter/`, then `.venv/bin/python scripts/run_local.py configs/g1/boolean.yaml --out results/g1 --jobs 8`, then `scripts/g1_report.py --boolean`.
3. Run the even-6 G1 batch (`configs/g1/parity6.yaml`, not started), to check that the ADF advantage grows with n.
4. Michael: run the CERES setup and the pilot array from `docs/CERES.md`. From its timings, decide whether the screening keeps the 1e11 budget; G2 needs only two winning budgets.
5. Tuning campaign on CERES (`configs/wp2/tuning.yaml`), then `scripts/make_tuning.py report`, then `scripts/make_screening.py write`, then the screening, then the G2 test. Ask Michael at the G2 gate.

## 2 November 2026 — G1 (WP0 + WP1) complete (gate later waived)

### What changed

- **WP0 literature check** is in `docs/lit-check.md`. The research plan now treats A6 as a test of an existing idea (skip connectivity in modular GP) at scale, and adds two WP2 baselines: A3 with levels-back 1 versus maximum, and A6 with skips to the inputs only.
- **Shared core** (`lmgp/core`):
  - program interface;
  - vectorised NumPy evaluator;
  - compute counter;
  - linear scaling;
  - seeded RNG streams from `configs/seeds.txt`;
  - an independent scalar reference interpreter, used only by the tests.
- **Selection**: standard lexicase, and epsilon-lexicase with semi-dynamic MAD epsilon.
- **Arms A1 and A2**: one shared tree implementation (`lmgp/arms/tree.py`). A2 adds Koza-style ADFs: two of them, ADF0 with 2 arguments and ADF1 with 3, hierarchical.
- **Benchmarks**:
  - synthetic compositional regression (L, R, noise);
  - even-n parity;
  - k-multiplexer;
  - SRBench loader via `pmlb`.
- **Runner**:
  - driven by YAML configs;
  - Parquet logs per generation and per run;
  - checkpoint and resume;
  - package versions and git commit recorded with every run.
- **Scripts**:
  - local parallel batch runner (`scripts/run_local.py`);
  - G1 report (`scripts/g1_report.py`);
  - pilot timing and CPU-hour estimate (`scripts/ceres/pilot_timing.py`).
- **Tests**: 71 tests, all passing (`pytest`).

All G1 numbers below come from code at commit `0daf0b4`. They were run locally on Michael's MacBook Air (8 cores).

### Decisions taken (scientific decisions delegated, 2 Nov)

**Compute counter**
- One unit is one node evaluated on one training case. A program's cost is `cost_per_case × n_train`.
- Every ADF call is charged in full (call node + arguments + body), even with identical arguments. There is no memoisation in A1/A2.
- ADF arguments are passed by value: each argument subtree runs once per call, however often the body reads it. An ADF program can therefore cost less per case than its inlined equivalent; that is the reuse effect under study. *Counter-semantics choice; decided, see below.*
- Validation evaluations are not charged; they are logged separately (`val_units`).
- A run stops as soon as the next program's evaluation would exceed the budget. The budget is never overshot (this is tested).

**Size cap**
- The cap is 500 expanded nodes and depth 17. Size and depth are measured on the fully inlined program, so the cap is the same quantity for every arm. *Fairness-relevant; decided, see below. It costs A2 noticeably.*

**Population rule**
- pop = 250 at B = 1e8 and doubles with each tenfold budget increase.
- This gives 250, 500, 1000, 2000 and 4000 for budgets 1e8 to 1e12. The rule is the same for every arm.

**Initialisation**
- Ramped half-and-half over depths 2–6, rejecting duplicates and programs that break the cap.
- A slot that fails 20 times at its depth tries one level lower, with the same method.
- The step-down is logged (`init_depth_lowered`). A2 needs it for about 21% of slots; A1 almost never does.

**Variation**
- 90% subtree crossover (branch-typed) and 10% subtree mutation (grow, depth 0–4), with the 90/10 internal/leaf rule.
- An invalid offspring is retried up to 10 times; after that the first parent is copied.

**Selection and fitness**
- Lexicase for Boolean tasks; epsilon-lexicase (semi-dynamic MAD) for regression.
- Linear scaling on regression. Non-finite outputs get error 1e30.
- There is no fitness caching for clones: every evaluation is charged.

**Synthetic tasks**
- Library of 6 two-argument sub-functions (g0–g5); d = 5 inputs on U[−2, 2]; units standardised.
- 256 train, 256 validation and 2048 test cases.
- Noise is added to train and validation only; test is noise-free.
- Ground truth and sub-function definitions are stored with each task.

**SRBench**
- 75/25 train/test split per seed, as in SRBench.
- 25% of train is held out for validation (champion selection), so GP fits on about 56% of rows against SRBench's 75%.
- Training is capped at 10k rows.

### G1 results

**Validation suite: passes.** 71 tests, covering:
- offspring validity;
- size and depth caps;
- determinism for a given seed;
- checkpoint and resume;
- cost equals the reference interpreter's node count, for random and bred programs of both arms;
- identical programs cost the same;
- repeated ADF calls charged in full;
- `expanded_size` and depth equal an explicit textual inlining;
- the runner charges exactly the sum of program costs and never exceeds the budget.

*Caveat:* the criterion "a cached module output is charged once per program evaluation" has no counterpart in A1/A2, which have no module cache. That test will be added with A5 in WP2.

**Boolean known results** (*A2 rows: old counter, superseded; see 3 November*). 30 runs per cell, pop 500, at most 100 generations, lexicase, stop at the first exact solution. Effort is Koza's minimum computational effort at z = 99%, with 95% bootstrap CIs.

| Task | Arm | Solved | Effort (node-eval units) | Effort (individuals) | Median gen. to solution | Median solution size (expanded) |
| --- | --- | --- | --- | --- | --- | --- |
| 6-mux | A1 | 30/30 | 2.15e7 [1.08e7, 2.39e7] | 5.5e3 | 6 | 41 |
| 6-mux | A2 | 30/30 | 4.47e7 [4.19e7, 4.47e7] | 8.5e3 | 10 | 89 |
| even-4 | A1 | 30/30 | 4.03e7 [2.35e7, 4.03e7] | 1.65e4 | 15 | 214 |
| even-4 | A2 | 30/30 | 9.13e7 [3.43e7, 1.05e8] | 3.3e4 | 17.5 | 256 |
| even-5 | A1 | 15/30 | 2.90e9 [1.88e9, 4.89e9] | 3.46e5 | 84 | 417 |
| even-5 | A2 | 26/30 | 4.24e8 [2.00e8, 6.56e8] | 1.08e5 | 42.5 | 389 |

- Tree GP solves 6-mux and even-4 parity in every run, at under 5e7 units. ✔
- **ADFs reduce effort on even-5 parity**, by 6.8× in units and 3.2× in individuals, with non-overlapping CIs. ✔
- They do **not** reduce effort on even-4 or 6-mux, where A1 needs only 6–15 generations. Koza (1994) reports the ADF advantage growing with parity order. With lexicase, even-4 is easy enough that A2's extra branches are pure overhead. (I have not checked Koza's exact even-3 and even-4 figures against the book.)
- To confirm that the advantage grows with n, an even-6 batch (same settings) is queued after the pilot. Its results will be added here.
- Before the review fixes, when the cap was on the uninlined cost, A2 on even-5 reached 29/30 at an effort of 1.3e8. Moving the cap to the inlined size (the correct, arm-neutral quantity) costs A2 about 3×, because hierarchical ADF calls inflate the inlined size quickly. A2 still clearly beats A1.

**SRBench sanity check (A1).** 10 runs per dataset, pop 1000 × 500 generations = 500k evaluations (SRBench's cap). Values are median test R², compared with medians from the published SRBench black-box results.

| Dataset | lmgp A1 | IQR | gplearn | EPLEX | AFP | Operon | Linear |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1027_ESL | 0.852 | 0.021 | 0.815 | 0.857 | 0.831 | 0.858 | 0.872 |
| 227_cpu_small | 0.956 | 0.013 | 0.526 | 0.954 | 0.930 | 0.972 | 0.709 |
| 230_machine_cpu | 0.780 | 0.124 | 0.716 | 0.815 | 0.832 | 0.685 | 0.802 |
| 556_analcatdata_apnea2 | 0.836 | 0.058 | −0.075 | 0.882 | 0.907 | 0.857 | −0.001 |
| 561_cpu | 0.965 | 0.022 | 0.928 | 0.927 | 0.937 | 0.993 | 0.856 |

- Tree GP with epsilon-lexicase and linear scaling lands among the published GP methods on all five datasets. ✔
  - It is above gplearn everywhere.
  - It is within about 0.05 of EPLEX and AFP.
  - It does this while fitting on fewer rows, because of the validation holdout.
- Median expanded model size is 210–340 nodes.
- Compute calibration: 500k evaluations cost 1.5e10–5.4e11 units on these datasets. The planned top budget of 1e12 is therefore a few times SRBench's budget. The pilot below gives timings.

**Pilot timings and CPU-hour estimate.** *(Filled in when the pilot finishes; see `results/pilot/pilot_estimate.txt`.)*

### Flagged decisions and open items

*Decided rather than left open (Michael, 2 Nov: no need to wait on scientific or methodology matters). Flagged here because they touch the counter and fairness between arms:*

- **By-value ADF arguments: kept.** An argument subtree is evaluated once per call, as in Koza's implementation, and any real interpreter would do the same. Re-evaluating it at every read would charge A2 as if it were inlined, removing the reuse benefit by construction.
- **Size cap on the inlined size: kept.** It is the only reading of "expanded nodes" that is the same quantity for every arm. It costs A2 a lot on Boolean tasks, but a cap on stored size would let modular arms represent much larger functions than A1 under the same nominal cap. That would confound H1, and the plan already has A1-size for exactly this question.

1. **CERES** (*resolved 3 November: see `docs/CERES.md`*). The original questions were:
   ```
   which sbatch qsub bsub condor_submit; sinfo --version
   sinfo -o "%P %l %c %m"
   sacctmgr show assoc user=$USER format=account,partition,qos
   scontrol show config | grep -iE "MaxArraySize|MaxJobCount|MaxTime"
   module avail 2>&1 | grep -iE "python|anaconda|conda|uv"
   df -h $HOME /scratch 2>/dev/null
   curl -sI https://github.com | head -1   # do nodes/login have internet (for pmlb)?
   ```
2. **A4's connectivity: checked in the authors' code** (the paper is paywalled); details in `docs/lit-check.md` §2.11.
   - As published, a tree reads up to 10 earlier trees (a sliding window).
   - Only the first 10 of the 20 trees see the raw inputs.
   - Every tree feeds a ridge model at the output.
   - So A4 is already partly A6-like. The paper must state that A6's additions are raw inputs at every level and unbounded lower-level reads.
3. **Laptop timings.** The MacBook Air throttles under sustained load. Treat the CPU-hour estimate as indicative until the pilot is repeated on CERES as a single job.
