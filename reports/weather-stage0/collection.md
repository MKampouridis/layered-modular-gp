# Weather plan Stage 0: collection

Plan: `docs/weather-a4-plan.md` (Stage 0 approved 5 December 2026; open questions decided by Fable on Michael's delegation, `docs/progress.md`). Facts only.

## Reproduction check (first CERES element)

One existing CERES run each of A1, A4 and `trees_ro` (seed index 0) rerun at the current commit into a scratch folder, `results/stage0_repro`, with the committed `scripts/ceres/runs.sge`; compared with the originals on champion, validation and test error and units used (timings excluded). Task indices from `expand_batch`:
- `configs/wp2/screening.yaml` task 10 (element 11 at COUNT=1): `a1__comp_L1_R1_n0.01_i0__b1e08__s000__9d0f6f9f`
- `configs/wp2/screening.yaml` task 10930 (element 10931): `a4__comp_L1_R1_n0.01_i0__b1e09__s000__dd5088c4`
- `configs/wp2/readout_controls.yaml` task 10 (element 11): `trees_ro__comp_L1_R1_n0.01_i0__b1e09__s000__384a079d`

## Submissions

All from ~/layered-modular-gp on CERES.

`git pull --ff-only` on CERES: a66e357..9775d76, a fast-forward; before it `git status` showed only the untracked file `Should`. `make_weather_stage0.py fetch` on the login node: the twelve PMLB sets in `data/pmlb` (5 were there). Before the submissions: `qstat -u mkampo` empty; no `results/stage0_repro`.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871964 | `qsub -t 11 -tc 1 -v CONFIG=configs/wp2/screening.yaml,COUNT=1,OUT=results/stage0_repro scripts/ceres/runs.sge` (reproduction, A1) | 2026-12-05 16:26:08 | 9775d76 | Claude (Opus) |
| 2871965 | `qsub -t 10931 -tc 1 -v CONFIG=configs/wp2/screening.yaml,COUNT=1,OUT=results/stage0_repro scripts/ceres/runs.sge` (reproduction, A4) | 2026-12-05 16:26:08 | 9775d76 | Claude (Opus) |
| 2871966 | `qsub -t 11 -tc 1 -v CONFIG=configs/wp2/readout_controls.yaml,COUNT=1,OUT=results/stage0_repro scripts/ceres/runs.sge` (reproduction, `trees_ro`) | 2026-12-05 16:26:08 | 9775d76 | Claude (Opus) |

Reproduction runs (2871964–2871966): all three `failed` 0 and `exit_status` 0, 35–65 s, peak memory 111–137 MB; no `Traceback`, `Error` or `Killed` in the logs. Compared on rag-server with the originals (`results/screening`, `results/readout_controls`), excluding `wall` and the commit fields:
- A1 (compute-3-13): `final.parquet` and `generations.parquet` identical (60 generations).
- A4 (compute-0-26): identical (82 generations).
- `trees_ro` (compute-0-34; the original ran on compute-0-37 in job 2871813): **different.** Generation 0's `best_train` and `champion_val` differ in the last digit (0.00119510392841688 against 0.0011951039284168793); the run then drifts: evals 36,370 against 36,384, units 999,984,640 against 999,986,176, test MSE 1.3025615508159433e-05 against 1.3025615508150693e-05 (equal to 12 digits). The log's first line shows numpy's dispatch disabled for X86_V3 on compute-0-37 but X86_V3 and X86_V4 on compute-0-34 (`scripts/ceres/env.sh`).

STOPPED by the rule in `docs/progress.md` ("identical, or nothing else is submitted"); returned to Fable. Nothing else submitted.

## Diagnostic (Fable's decision, `docs/progress.md` a9b47d1)

Before it: `qstat -u mkampo` empty; no `results/stage0_repro_blas`.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871967 | `qsub -t 11 -tc 1 -q "all.q@compute-3-1*" -v CONFIG=configs/wp2/readout_controls.yaml,COUNT=1,OUT=results/stage0_repro_blas,OPENBLAS_CORETYPE=Haswell scripts/ceres/runs.sge` (`trees_ro` on an AVX-512 node with OpenBLAS's Haswell kernels) | 2026-12-05 16:32:57 | 9775d76 | Claude (Opus) |

Result (2871967): compute-3-11, `failed` 0, `exit_status` 0, 50 s, 117 MB; log first line `[numpy off: X86_V3 X86_V4]`, no `Traceback`, `Error` or `Killed`. `final.parquet` and `generations.parquet` (73 rows) **identical to the original** (excluding `wall` and commit): evals 36,384, units 999,986,176, test MSE 1.3025615508150693e-05; different from the 5 December rerun. Cause confirmed: OpenBLAS's CPU-specific kernels. Fix: `export OPENBLAS_CORETYPE=Haswell` in `scripts/ceres/env.sh` (nothing under `lmgp/` changed); `runs.sge` prints the value; `docs/CERES.md` corrected.

`git pull --ff-only` on CERES: 9775d76..ee0e2d1 (before it only `Should` untracked). Before the confirmation: `qstat -u mkampo` empty; no `results/stage0_repro_env`.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871968 | `qsub -t 11 -tc 1 -q "all.q@compute-3-1*" -v CONFIG=configs/wp2/readout_controls.yaml,COUNT=1,OUT=results/stage0_repro_env scripts/ceres/runs.sge` (confirmation through the committed `env.sh`) | 2026-12-05 16:34:41 | ee0e2d1 | Claude (Opus) |

Result (2871968): compute-3-13, `failed` 0, `exit_status` 0, 50 s, 119 MB; log first line `[numpy off: X86_V3 X86_V4] [openblas: Haswell]`, clean. `final.parquet` and `generations.parquet` identical to the original. Reproduction check passed; Stage 0 proceeds.

## Tuning (`configs/weather/stage0_tuning.yaml`, 300 runs, 60 elements of 5)

Before it: `qstat -u mkampo` empty; no `results/stage0_tuning`; `batch_tasks.py status`: 300 tasks, 0 done.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871969 | `qsub -t 1 -tc 1 -v CONFIG=configs/weather/stage0_tuning.yaml,COUNT=5,OUT=results/stage0_tuning scripts/ceres/runs.sge` (tuning test element) | 2026-12-05 16:36:03 | ee0e2d1 | Claude (Opus) |

Tuning test element (2871969): compute-0-35, `failed` 0, `exit_status` 0, 1,912 s, 160 MB; log first line `[numpy off: X86_V3 X86_V4] [openblas: Haswell]`, no `Traceback`, `Error` or `Killed`; 5 `final.parquet` in `results/stage0_tuning` (`a4_noread`, tuning instance 100, seeds 100–104), units 9,999,969,536–9,999,994,624 (within 1e10), 380–384 s a run. Before the rest: no mkampo jobs in `qstat`.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871974 | `qsub -t 2-60 -tc 60 -v CONFIG=configs/weather/stage0_tuning.yaml,COUNT=5,OUT=results/stage0_tuning scripts/ceres/runs.sge` | 2026-12-05 17:11:34 | ee0e2d1 | Claude (Opus) |

Tuning array (2871974): finished by 18:21 UTC 5 Dec; 59 elements, all `failed` 0 and `exit_status` 0, 1,377–3,846 s; 59 logs, all with `[openblas: Haswell]`, none with `Traceback`, `Error` or `Killed`; 300 `final.parquet`. Rsynced to rag-server. `make_weather_stage0.py tuned`: 300 of 300 runs; chosen configuration 4 (n_trees 20, p_crossover 0.435, p_macro 0.275, p_mutation 0.29), mean rank 3.0, tied with configuration 5; the tie goes to the lower number, as in the screening tuning (`lmgp/run/tuning.py`, sorted by mean rank then configuration). Tuned k is 20, so no k = 20 batch. `write`: `stage0_isolation.yaml` 2,880 runs (288 elements of 10), `stage0_public.yaml` 480 runs (480 elements of 1).

Test elements chosen: 0a elements 1 (A4), 97 (`a4_noread`), 193 (`trees_ro`), each 10 runs of comp_L1_R1_n0, instance 1, 1e9, seeds 10–19; 0b timing elements 81 (A1), 201 (`trees_ro`), 321 (`a4_noread`), 441 (A4), each one run on 197_cpu_act, seed 10, budget 2e11.

`git pull --ff-only` on CERES: ee0e2d1..b81f11b (only `Should` untracked before). Before both: no mkampo jobs in `qstat`; no `results/stage0_isolation` or `results/stage0_public`.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871989 | `qsub -t 1-193:96 -tc 3 -v CONFIG=configs/weather/stage0_isolation.yaml,COUNT=10,OUT=results/stage0_isolation scripts/ceres/runs.sge` (0a test elements 1, 97, 193) | 2026-12-05 18:22:59 | b81f11b | Claude (Opus) |
| 2871990 | `qsub -t 81-441:120 -tc 4 -v CONFIG=configs/weather/stage0_public.yaml,COUNT=1,OUT=results/stage0_public scripts/ceres/runs.sge` (0b timing elements 81, 201, 321, 441: 197_cpu_act) | 2026-12-05 18:22:59 | b81f11b | Claude (Opus) |

0a test elements (2871989): element 1 (A4) compute-0-37 (AVX2-only class), 1,471 s; 97 (`a4_noread`) compute-0-35, 762 s; 193 (`trees_ro`) compute-0-35, 641 s; all `failed` 0, `exit_status` 0, peak memory 133–136 MB; logs show `[openblas: Haswell]`, no `Traceback`, `Error` or `Killed`; 30 `final.parquet` in `results/stage0_isolation`, maximum units 999,997,952 / 999,998,208 / 999,999,232 (within 1e9). Results not read. 0b element 81 (A1, 197_cpu_act) finished: `failed` 0, `exit_status` 0, 1,227 s, units 179,998,009,344. Before the rest: 3 mkampo elements running (2871990).

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871993 | `qsub -t 2-96 -tc 60 -v CONFIG=configs/weather/stage0_isolation.yaml,COUNT=10,OUT=results/stage0_isolation scripts/ceres/runs.sge` (A4) | 2026-12-05 18:48:37 | b81f11b | Claude (Opus) |
| 2871994 | `qsub -t 98-192 -tc 60 -v CONFIG=configs/weather/stage0_isolation.yaml,COUNT=10,OUT=results/stage0_isolation scripts/ceres/runs.sge` (`a4_noread`) | 2026-12-05 18:48:37 | b81f11b | Claude (Opus) |
| 2871995 | `qsub -t 194-288 -tc 60 -v CONFIG=configs/weather/stage0_isolation.yaml,COUNT=10,OUT=results/stage0_isolation scripts/ceres/runs.sge` (`trees_ro`) | 2026-12-05 18:48:37 | b81f11b | Claude (Opus) |

At most 180 of these run at once, plus the 3 timing elements: within 200.

0b timing elements (2871990), all `failed` 0, `exit_status` 0, logs `[openblas: Haswell]`, no `Traceback`, `Error` or `Killed`, peak memory 334–388 MB; one run each on 197_cpu_act (budget 1.8e11 units actually used of 2e11 in the id): A1 1,227 s, `trees_ro` 2,922 s, `a4_noread` 2,233 s, A4 3,562 s. (The logs' last lines print test R²; not read for any decision.)

**Cost projection (Fable's ceiling, `docs/progress.md`).** 0b's budgets sum to 836 × 1e10 units per arm. 0b at the measured 197_cpu_act rates: 128 CPU-hours; at the synthetic rates (A4 0.246 h per 1e10, `a4_noread` 384 s, `trees_ro` and A1 466 s): 511; at A4's synthetic rate for every arm (the most pessimistic): 823. Used or committed so far: tuning 34.4 CPU-hours (2871969, 2871974), timings 2.7; 0a projected from its test elements scaled linearly to 1e10: about 420. Stage 0 projected: about 590–970 CPU-hours, at most about 1,280 under the most pessimistic assumption — within the approved 1,300. 0b submitted.

Before it: 144 mkampo elements running (0a); 4 `final.parquet` in `results/stage0_public` (the timing runs, skipped by the array). `-tc 20` keeps the total at most 200 while the three 0a arrays (`-tc 60` each) run.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871996 | `qsub -t 1-480 -tc 20 -v CONFIG=configs/weather/stage0_public.yaml,COUNT=1,OUT=results/stage0_public scripts/ceres/runs.sge` (0b; elements 81, 201, 321, 441 skip their finished run) | 2026-12-05 19:34:51 | b81f11b | Claude (Opus) |

Baselines (rag-server, 5 Dec, lightgbm 4.7.0): `make_weather_stage0.py baselines` wrote `reports/weather-stage0/baselines.csv`, 240 rows (ridge and LightGBM, 12 sets × 10 seeds). Not read.

## Completion

0a arrays (2871993, 2871994, 2871995) finished by 23:15 UTC 5 Dec; 0b array (2871996) by 03:55 UTC 6 Dec. All 95 + 95 + 95 + 480 elements `failed` 0 and `exit_status` 0; every log with `[openblas: Haswell]`, none with `Traceback`, `Error` or `Killed`. `results/stage0_isolation`: 2,880 `final.parquet`; `results/stage0_public`: 480. CPU-hours (sum of `ru_wallclock`): 0a arrays 116.9 + 74.4 + 65.6, 0b 157.4; Stage 0 in all about 453 (with tuning 34.4, test and timing elements about 4). Rsynced to rag-server. `make_weather_stage0.py test --results results/stage0_isolation --public results/stage0_public`: output in `reports/weather-stage0/test.txt`.
