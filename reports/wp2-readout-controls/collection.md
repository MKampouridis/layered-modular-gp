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
