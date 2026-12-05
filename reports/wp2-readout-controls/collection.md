# WP2 readout controls: collection

Plan: `docs/readout-controls-plan.md` (approved 4 December 2026). Facts only.

## Submissions

All from ~/layered-modular-gp on CERES, after `git pull --ff-only` (30ef77c..9a5e136, a fast-forward; before it `git status` showed only the untracked file `Should`). Before each submission `qstat -u mkampo` was checked and the results folder did not exist.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871758 | `qsub -t 1-61:60 -tc 2 -v CONFIG=configs/wp2/readout_tuning.yaml,COUNT=5,OUT=results/readout_tuning scripts/ceres/runs.sge` (tuning, test elements 1 and 61) | 2026-12-04 11:44:50 | 9a5e136 | Claude, Sonnet helper |

Test elements (2871758): element 1 (`trees_ro`, 5 runs) on compute-0-24, 1,915 s; element 61 (`a5_ro`, 5 runs) on compute-3-11, 3,851 s; both `failed` 0 and `exit_status` 0, peak memory 183 and 192 MB; 10 `final.parquet` in `results/readout_tuning` (tuning instance 100, seeds 100–104 for each arm), every run within its 1e10 budget; no `Traceback`, `Error` or `Killed` in the logs. Per-run wall-clock: `trees_ro` 303–466 s, `a5_ro` 644–796 s (from the logs' last three runs each).

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871760 | `qsub -t 2-60 -tc 60 -v CONFIG=configs/wp2/readout_tuning.yaml,COUNT=5,OUT=results/readout_tuning scripts/ceres/runs.sge` (tuning, `trees_ro`) | 2026-12-04 12:50:28 | 9a5e136 | Claude, Sonnet helper |
| 2871761 | `qsub -t 62-120 -tc 60 -v CONFIG=configs/wp2/readout_tuning.yaml,COUNT=5,OUT=results/readout_tuning scripts/ceres/runs.sge` (tuning, `a5_ro`) | 2026-12-04 12:50:28 | 9a5e136 | Claude, Sonnet helper |

Before both: `qstat -u mkampo` showed no jobs; 10 `final.parquet` under `results/readout_tuning` (the test elements').

Tuning arrays: 2871760 and 2871761 ended at 13:36:45 and 15:49:40 UTC (last element, `qacct`); `qacct`: 59 elements each, all `failed` 0 and `exit_status` 0; 118 logs, none with `Traceback`, `Error` or `Killed`. On CERES 600 `final.parquet` under `results/readout_tuning`, no `RUNNING` lock; `run_local.py configs/wp2/readout_tuning.yaml --collect --out results/readout_tuning` on the login node (10 s): "collected 600 runs". The rsync brought 600 `final.parquet` files to this server.

`make_readout_controls.py tuned` (this server): chosen `a5_ro` configuration 6 (mean rank 1.67), `trees_ro` configuration 5 (mean rank 4.33); written to `configs/wp2/readout_tuned.yaml`, ranks in `tuning_ranks.csv`. `make_readout_controls.py write`: "1920 runs -> configs/wp2/readout_controls.yaml".

## Main runs

Before the first submission: `git pull --ff-only` on CERES (9a5e136..a66e357, a fast-forward; before it `git status` showed only the untracked file `Should`); `results/readout_controls` did not exist; `batch_tasks.py status`: "1920 tasks, 0 done, 1920 to do; 192 array elements at COUNT=10"; `qstat -u mkampo` showed 54 regime-fusion-gp elements running (2871792, 2871793). Run ids of the test elements, printed first: element 1 is runs 0–9, `trees_ro__comp_L1_R1_n0_i0__b1e09__s000` to `s009`; element 97 is runs 960–969, `a5_ro__comp_L1_R1_n0_i0__b1e09__s000` to `s009`.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871806 | `qsub -t 1-97:96 -tc 2 -v CONFIG=configs/wp2/readout_controls.yaml,COUNT=10,OUT=results/readout_controls scripts/ceres/runs.sge` (test elements 1 and 97) | 2026-12-04 15:53:13 | a66e357 | Claude (Opus) |

Test elements (2871806): element 1 (`trees_ro`) on compute-1-29, 626 s; element 97 (`a5_ro`) on compute-0-37, 3,076 s; both `failed` 0 and `exit_status` 0, peak memory 134 and 137 MB; 20 `final.parquet` under `results/readout_controls` (10 per arm, the run ids printed above), no `RUNNING` lock; largest units used 999,997,952 of the 1e9 budget; no `Traceback`, `Error` or `Killed` in the logs. Their results were not read.

Before 2871813 and 2871814: `qstat -u mkampo` showed 9 regime-fusion-gp elements running; 20 runs under `results/readout_controls` (the test elements').

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871813 | `qsub -t 2-96 -tc 60 -v CONFIG=configs/wp2/readout_controls.yaml,COUNT=10,OUT=results/readout_controls scripts/ceres/runs.sge` (`trees_ro`) | 2026-12-04 16:53:44 | a66e357 | Claude (Opus) |
| 2871814 | `qsub -t 98-192 -tc 60 -v CONFIG=configs/wp2/readout_controls.yaml,COUNT=10,OUT=results/readout_controls scripts/ceres/runs.sge` (`a5_ro`) | 2026-12-04 16:53:44 | a66e357 | Claude (Opus) |

Main arrays: 2871813 ended 19:08:26 UTC 4 Dec and 2871814 at 02:38:05 UTC 5 Dec (last element, `qacct`); 95 elements each, all `failed` 0 and `exit_status` 0; 190 logs, none with `Traceback`, `Error` or `Killed`. On CERES 1,920 `final.parquet` under `results/readout_controls`, no `RUNNING` lock; `run_local.py configs/wp2/readout_controls.yaml --collect --out results/readout_controls` on the login node (34 s): "collected 1920 runs". The rsync brought 1,920 `final.parquet` files to this server.

- `final_runs.csv.gz` is `readout_controls_final.parquet` (1,920 rows, 960 per arm) without `model` and `readout_w`. All rows record commit a66e357 and `git_dirty` True (the untracked file `Should` on CERES, as in the screening).
- `rule.txt` is the output of `make_readout_controls.py test --results results/readout_controls` (this server, 5 Dec). Its last line: "a5_ro beats trees_ro at >= 1 budget on 22 of 52 planned tasks (20 of 48 regression, 2 of 4 Boolean); needs 26 -> FAIL". Reverse direction (reported only): 13 of 52.
