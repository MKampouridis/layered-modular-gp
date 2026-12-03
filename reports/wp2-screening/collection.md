# WP2 screening: collection

Collected 3 December 2026 from CERES (`configs/wp2/screening.yaml`, results in `~/layered-modular-gp/results/screening`). Facts only; the G2 output is in `g2.txt`.

## Runs

- Planned: 18,720.
- Finished: 18,713 (`batch_tasks.py status`: "18720 tasks, 18713 done, 7 to do").
- Still going: none. `qstat -u mkampo` on CERES shows no jobs.
- Not finished at the first collection: 7, all arm A6 or A6-inputs (rerun and collected later; see "Second collection"). By arm, the finished runs are A1 2,080, A2 2,080, A3 2,080, A3-lb1 2,080, A3-lbmax 2,080, A4 2,080, A5 2,080, A6 2,079, A6-inputs 2,074 (2,080 planned for each). All A1 and A5 runs are finished.

## Collection steps

- On CERES, `python scripts/run_local.py configs/wp2/screening.yaml --collect --out results/screening` ran on the login node in 4 min 23 s and printed "collected 18713 runs -> results/screening/screening_final.parquet".
- The rsync of the brief copied 18,713 `final.parquet` files and `screening_final.parquet` to this server (385 MB in `results/screening`, git-ignored).
- `make_screening.py g2` ran on this server in 19 s and exited 0; its whole output is `g2.txt`.
- `final_runs.csv.gz` is `screening_final.parquet` (18,713 rows) without `model` and `readout_w`. No other column holds text longer than 200 characters.

## The seven unfinished tasks

Task numbers are SGE array elements; task N is run index N−1 of the config (the log lines say "tasks N−1..N−1"). Everything below was read-only.

| Task | Run folder | SGE job | Log start (UTC) | Checkpoint written (UTC) | Gen in checkpoint | Units used / budget | RUNNING lock last touched (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16622 | `a6__parity8__b1e11__s001__a86dc704` | 2869863 | 2026-11-14 02:42:13 | 2026-11-14 04:07:25 | 3075 | 51,719,269,632 / 1e11 | 2026-11-14 04:07:33 |
| 17794 | `a6_inputs__comp_L1_R4_n0.1_i0__b1e10__s003__a8c0d096` | 2869863 | 2026-11-14 03:52:13 | 2026-11-14 04:07:02 | 775 | 9,323,140,096 / 1e10 | 2026-11-14 04:07:32 |
| 18204 | `a6_inputs__comp_L1_R1_n0_i0__b1e11__s003__90a6438c` | 2869865 | 2026-11-14 02:55:28 | 2026-11-14 04:06:43 | 450 | 15,022,899,968 / 1e11 | 2026-11-14 04:07:30 |
| 18248 | `a6_inputs__comp_L1_R2_n0.01_i0__b1e11__s007__06290a61` | 2869865 | 2026-11-14 02:58:42 | 2026-11-14 04:05:34 | 750 | 37,134,911,744 / 1e11 | 2026-11-14 04:07:27 |
| 18276 | `a6_inputs__comp_L1_R3_n0.01_i0__b1e11__s005__60b4534e` | 2869865 | 2026-11-14 03:00:12 | 2026-11-14 04:06:27 | 825 | 33,563,406,592 / 1e11 | 2026-11-14 04:07:31 |
| 18280 | `a6_inputs__comp_L1_R3_n0.01_i0__b1e11__s009__b454641c` | 2869865 | 2026-11-14 03:00:12 | 2026-11-14 04:06:43 | 1425 | 43,829,897,472 / 1e11 | 2026-11-14 04:07:29 |
| 18356 | `a6_inputs__comp_L2_R2_n0_i0__b1e11__s005__3afce6de` | 2869865 | 2026-11-14 03:07:42 | 2026-11-14 04:07:20 | 925 | 46,632,141,824 / 1e11 | 2026-11-14 04:07:29 |

- Each run folder holds only `RUNNING` and `ckpt.pkl` (no `final.parquet`). The checkpoints are 3.5 to 9.6 MB.
- **SGE logs.** Each task has exactly one log, `logs/lmgp.o<job>.<task>`, of one line (106 bytes). Its first and last line are the same line, so there is no later output. The seven lines, all on `compute-0-40.local` with `[numpy off: X86_V3]`:
  - `2026-11-14T02:42:13Z ... configs/wp2/screening.yaml tasks 16621..16621` (`lmgp.o2869863.16622`)
  - `2026-11-14T03:52:13Z ... tasks 17793..17793` (`lmgp.o2869863.17794`)
  - `2026-11-14T02:55:28Z ... tasks 18203..18203` (`lmgp.o2869865.18204`)
  - `2026-11-14T02:58:42Z ... tasks 18247..18247` (`lmgp.o2869865.18248`)
  - `2026-11-14T03:00:12Z ... tasks 18275..18275` (`lmgp.o2869865.18276`)
  - `2026-11-14T03:00:12Z ... tasks 18279..18279` (`lmgp.o2869865.18280`)
  - `2026-11-14T03:07:42Z ... tasks 18355..18355` (`lmgp.o2869865.18356`)
- **`qacct -j <job> -t <task>`** answered for all seven, with the same values each time: queue `all.q`, host `compute-0-40.local`, qsub_time `Wed Nov 11 11:19:15 2026` (job 2869863) or `11:19:16` (job 2869865), `start_time -/-`, `end_time -/-`, `failed 19 : before writing exit_status`, `exit_status 0`, `ru_wallclock 0s`, `cpu 0.000s`, `mem 0.000Bs`.
- All seven ran on one node, and the last touch of every lock and the last checkpoints fall within the same 2 minutes (04:05:34 to 04:07:33 UTC on 14 November). Nothing was written for any of them after that.

## Code and records

- Every one of the 18,713 finished runs records `git_commit` `30ef77c3d10e0feba1b8ef3cfc5976b5a5a8334e`, the commit checked out on CERES.
- Every one of them also records `git_dirty` = True.

## Unexpected

- The seven runs above stopped without any SGE exit record, which is not what the decision entry of 3 December assumed ("left to finish"); see the correction in `docs/progress.md`.
- `git_dirty` is True for all 18,713 runs. `git status --short` on CERES shows one entry, an untracked file named `Should` in the repository folder. I did not check whether that is what sets the flag, and I changed nothing.

## Second collection, after the reruns (3 December 2026)

- All seven reruns (jobs 2871710–2871716, below) left the queue by 22:57 UTC. `qacct`: `failed` 0 and `exit_status` 0 for each; hosts compute-3-16, 3-13, 0-24, 1-39, 1-37, 3-16, 3-13; ends between 19:47:29 (task 17794, 69 s, it was nearly finished) and 22:51:06 (task 18204, 11,086 s).
- Each log now has three lines (start, a JSON result line, "done"); none contains `Traceback`, `Error` or `Killed`. Each of the seven run folders now holds `final.json`, `final.parquet` and `generations.parquet`, and no `RUNNING` lock.
- `scripts/ceres/batch_tasks.py status configs/wp2/screening.yaml --out results/screening`: "18720 tasks, 18720 done, 0 to do".
- `run_local.py ... --collect --out results/screening` on the login node: 96 s, "collected 18720 runs -> results/screening/screening_final.parquet". The rsync brought 18,720 `final.parquet` files to this server.
- `final_runs.csv.gz` is replaced by the new collection: 18,720 rows, 2,080 per arm; all record commit 30ef77c and `git_dirty` True.
- `make_screening.py g2` (19 s, exit 0) gives output identical to `g2.txt`, byte for byte, so `g2.txt` is unchanged. G2 reads only arms A1 and A5, which were complete before.
- Unexpected, not followed up: the modification times of the new files on CERES are about 1 h 51 min later than the job ends `qacct` gives (task 17794: job ended 19:47:29, `final.parquet` dated 21:38:19; task 18204: 22:51:06 against 00:41:57 on 4 December, which was still in the future when read at 23:09 UTC). The file server's clock seems ahead of the cluster's; the checkpoint times in the table above are file times too.

## Submissions

Seven reruns, each from ~/layered-modular-gp on CERES, command `qsub -t <task> -tc 1 -v CONFIG=configs/wp2/screening.yaml,COUNT=1,OUT=results/screening scripts/ceres/runs.sge`.

| task | job id | command | submitted (UTC) | commit on CERES (30ef77c, untracked file `Should` present) | by |
|---|---|---|---|---|---|
| 16622 | 2871710 | `qsub -t 16622 -tc 1 -v CONFIG=configs/wp2/screening.yaml,COUNT=1,OUT=results/screening scripts/ceres/runs.sge` | 2026-12-03 19:46:13 | 30ef77c | Claude, Sonnet helper |
| 17794 | 2871711 | `qsub -t 17794 -tc 1 -v CONFIG=configs/wp2/screening.yaml,COUNT=1,OUT=results/screening scripts/ceres/runs.sge` | 2026-12-03 19:46:13 | 30ef77c | Claude, Sonnet helper |
| 18204 | 2871712 | `qsub -t 18204 -tc 1 -v CONFIG=configs/wp2/screening.yaml,COUNT=1,OUT=results/screening scripts/ceres/runs.sge` | 2026-12-03 19:46:14 | 30ef77c | Claude, Sonnet helper |
| 18248 | 2871713 | `qsub -t 18248 -tc 1 -v CONFIG=configs/wp2/screening.yaml,COUNT=1,OUT=results/screening scripts/ceres/runs.sge` | 2026-12-03 19:46:15 | 30ef77c | Claude, Sonnet helper |
| 18276 | 2871714 | `qsub -t 18276 -tc 1 -v CONFIG=configs/wp2/screening.yaml,COUNT=1,OUT=results/screening scripts/ceres/runs.sge` | 2026-12-03 19:46:16 | 30ef77c | Claude, Sonnet helper |
| 18280 | 2871715 | `qsub -t 18280 -tc 1 -v CONFIG=configs/wp2/screening.yaml,COUNT=1,OUT=results/screening scripts/ceres/runs.sge` | 2026-12-03 19:46:16 | 30ef77c | Claude, Sonnet helper |
| 18356 | 2871716 | `qsub -t 18356 -tc 1 -v CONFIG=configs/wp2/screening.yaml,COUNT=1,OUT=results/screening scripts/ceres/runs.sge` | 2026-12-03 19:46:17 | 30ef77c | Claude, Sonnet helper |
