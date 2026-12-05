# Weather plan Stage 0: collection

Plan: `docs/weather-a4-plan.md` (Stage 0 approved 5 December 2026; open questions decided by Fable on Michael's delegation, `docs/progress.md`). Facts only.

## Reproduction check (first CERES element)

One existing CERES run each of A1, A4 and `trees_ro` (seed index 0) rerun at the current commit into a scratch folder, `results/stage0_repro`, with the committed `scripts/ceres/runs.sge`; compared with the originals on champion, validation and test error and units used (timings excluded). Task indices from `expand_batch`:
- `configs/wp2/screening.yaml` task 10 (element 11 at COUNT=1): `a1__comp_L1_R1_n0.01_i0__b1e08__s000__9d0f6f9f`
- `configs/wp2/screening.yaml` task 10930 (element 10931): `a4__comp_L1_R1_n0.01_i0__b1e09__s000__dd5088c4`
- `configs/wp2/readout_controls.yaml` task 10 (element 11): `trees_ro__comp_L1_R1_n0.01_i0__b1e09__s000__384a079d`

## Submissions

All from ~/layered-modular-gp on CERES.
