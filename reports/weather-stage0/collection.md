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
