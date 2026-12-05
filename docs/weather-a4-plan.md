# Plan for approval: A4's readout GP for temperature derivatives

**Status: APPROVED by Michael on 5 December 2026 ("go ahead"), with the proposal on each of the eleven points below. This covers Stage 0 only: build (Opus), review, then CERES with test elements first. Stage 1 needs a second yes after Stage 0 is read, and the 2026 paper's data from Michael.** Written by Claude (Fable), 5 December 2026.

Marks: ‡ = from memory, unverified. § = my estimate, not yet timed. Other figures are from `reports/wp2-readout-controls/summary.md` or the file named.

## 1. Question

1. **Stage 0.** What gives A4 its lead over independent trees with the same readout (A4 beats `trees_ro` on 34 of 48 tasks, with about half its error), and does a readout arm beat tree GP on public data?
2. **Stage 1.** On daily temperature, does that arm beat tree GP and at least match the best conventional model, on test years and locations nobody has opened?

**Two facts that change the brief.**
- SMGP (SWEVO 2019) and Decomposition GP (ASOC 2018) are **rainfall** papers (42 cities; abstracts read). Their figures are not comparable with temperature. The temperature papers are IJF 2017 (wavelet networks and GP; not read) and AI Review 2026.
- The 2026 paper compares 17 models on 65 locations and has **no GP arm**. That is the gap this plan fills.

## 2. Stage 0: isolate A4's lead, then public benchmarks

**0a. Isolation (synthetic).** A4 and `trees_ro` differ in four things at once: reads between trees, k (20 against 12), tree depth (2 against the shared caps) and tuning. One new arm separates them.

| Arm | Reads between trees | k | Tree depth | Tuning |
| --- | --- | --- | --- | --- |
| A4 | window of half the trees | 20 (tuned from 10, 14, 20, 24) | 2 | as screened (`tuned.yaml`) |
| `a4_noread` (new) | none; every tree reads the inputs | tuned from 10, 14, 20, 24 | 2 | same procedure and ranges as A4: 20 configurations, 3 synthetic tuning tasks, 5 seeds, 1e10 |
| `trees_ro` | none | 12 | shared caps | as run (`readout_tuned.yaml`) |

- A4 against `a4_noread` differs only in the reads. `a4_noread` against `trees_ro` shows many shallow trees against fewer deep ones.
- Tasks: the 48 synthetic cells on **instance 1**, never run before, with seeds 10–19, so nothing is read a second time. All three arms are rerun there. Budgets 1e9 and 1e10.
- Runs: 300 tuning + 3 × 48 × 2 × 10 = 2,880 main.
- If `a4_noread`'s tuned k is not 20, it is also run at k = 20 (960 runs, descriptive).

**0b. Public benchmarks.** Twelve PMLB black-box sets, 10 seeds, SRBench splits (`lmgp/bench/srbench.py`). Arms: A1, `trees_ro`, `a4_noread`, A4, with the settings above; ridge and LightGBM on the raw inputs.
- Sets: the five cached (1027_ESL, 227_cpu_small, 230_machine_cpu, 556_analcatdata_apnea2, 561_cpu) plus 529_pollen, 503_wind, 225_puma8NH, 197_cpu_act, 666_rmftsa_ladata, 547_no2 and 560_bodyfat. The seven were picked from memory‡ as real-world sets; all twelve names exist in `data/srbench/black-box_results.feather`.
- Budget per run: 3.9e7 units per training case, which is 1e10 on the synthetic tasks' 256 cases. 480 runs.
- Published medians for FEAT, MRGP, Operon and LGBM (same file) are printed beside ours, with no rule: splits and budgets differ.
- Disclosed: the five cached sets were chosen at G1 because GP beats linear regression on them, and I saw the published medians for all twelve while checking the names.

**Rules, fixed now.** The test is the readout controls' (one-sided Mann–Whitney U on test MSE, 10 runs against 10, p below 0.05 and a better median; Holm over the two budgets in 0a). A missing run gives INCOMPLETE.
- **R0a (which arm is carried).** If A4 beats `a4_noread` on at least 24 of 48 tasks, A4 is carried and the reads are credited. Otherwise `a4_noread` is carried and the claim is "many shallow trees under a readout", not modular reads.
- **R0b (whether Stage 1 is planned).** The carried arm must (i) beat A1 on at least 6 of the 12 sets and lose on at most 2, and (ii) have a higher median test R² than ridge on at least 9 of 12.
- R0b fails: Stage 1 is not run. The isolation result goes into the screening write-up, and the weather idea returns to Michael without a method claim.

## 3. Stage 1: temperature

**Data. None is on this server** (search of the home directory: only CPU-temperature logs). Michael must supply one of:
- (a) **the 2026 paper's files** (preferred): NOAA daily maximum and minimum for the 65 locations in Europe, North America and Australia, with each location's training and test dates, and if possible its per-location results and benchmark code;
- (b) a public rebuild from NOAA GHCN-Daily, or ECA&D for Europe. Licence and access terms‡ are for Michael to check; station choice and gap-filling would then be ours, and the paper's figures would no longer be comparable.

**Target and features, as in the 2026 paper.**
- Daily average temperature (DAT) = (maximum + minimum) / 2, in °F; 29 February dropped.
- The model predicts the next day's DAT from the paper's feature table (day index, the last week, earlier years, day-of-year mean and variance, differences).
- It is fitted once and applied recursively over the horizon, with no refitting.
- GP fitness is one-step training MSE. The champion is chosen on one-step MSE over the last two training years, held out as validation.
- During recursion every model's forecast is clipped to the location's training range ± 10 °F, so that one unstable expression cannot decide a location.

**Indices and pricing link.** CAT = sum of DAT over the window. HDD = sum of max(65 − DAT, 0), and CDD the reverse. Errors are the paper's: absolute percentage error of the index, RMSE, MAE. Pricing follows the paper's pricing experiment, on the carried arm and the best baseline only, as description outside the marks.

**Baselines, all on the same features, dates and clipping.**
- Day-of-year climatology with a linear trend.
- Seasonal models: the paper's two Ornstein–Uhlenbeck models (Alaton; Benth) and ARMA/ARIMA, from its code if supplied, otherwise rebuilt.
- Ridge; LightGBM; Random Forest and XGBoost (the paper's best at the long horizons).
- A1 (tree GP with linear scaling) and `trees_ro` at the same budget.
- The 2026 paper's published per-location figures where data and dates are identical. IJF 2017's wavelet-network and GP figures only where cities and periods coincide (to be checked by Michael).
- GP arms keep their synthetic-tuned settings, with no tuning on temperature. The conventional models are tuned by the paper's nested cross-validation. This leans against the GP.

**Sealed protocol.**
- 15 development locations, drawn by a fixed seed; 50 sealed locations.
- Everything is built, timed and controlled on the development locations.
- The test period of the 50 sealed locations is opened once, by the final report. The loader refuses it without a flag, and the opening is logged with the commit.
- Limit: the paper's results on those periods are published. No choice here used them, but I saw a few rank averages in its text while reading.

**Planted-signal control (development locations, before the seal is opened).** Per location, fit trend, Fourier seasonality, AR(3) and seasonal variance, then simulate series of the same length.
- Null: the simulation as fitted, linear by construction.
- Plants: an asymmetric mean-reversion term added, sized so that the true model's one-step MSE is 1%, 2%, 5% or 10% below the linear model's.
- 15 × 5 series, 5 runs each: 375 runs.
- **Control marks.** On the null the carried arm must not beat ridge (Wilcoxon over the 15 series, p not below 0.05). At the 5% plant it must recover at least half the true gain on at least 12 of 15 series.
- If either fails, the sealed test is not opened and the plan returns to Michael.

**Pass marks on the 50 sealed locations.** Unit: the location. The carried arm's figure is the median of its 10 runs.
- **T1 (method).** Against A1 at equal compute: lower CAT percentage error on the mid-90-day window (the season starting 4.5 months after the training data end, the paper's headline horizon); one-sided Wilcoxon signed-rank, p below 0.05.
- **T2 (application).** Against the best conventional model, named in advance as the one with the lowest median error on the development locations: median paired ratio of CAT error at most 1.00, and of 365-day DAT RMSE at most 1.02. No significance is required, and none is claimed.

| Outcome | What follows |
| --- | --- |
| T1 and T2 | Paper: a readout GP for temperature derivatives that matches the best models with closed-form equations. The pricing experiment and the equations are written up. |
| T1 only | A short methods result (readout GP beats tree GP on real series). No weather claim. |
| T2 only | Reported; tree GP does as well, so there is no method contribution. |
| Neither | Stop. The control says whether a 5% effect would have been found. Nothing is rerun on the sealed data. |

## 4. Cost and build

| Part | Runs | CPU-hours | Basis |
| --- | --- | --- | --- |
| 0a tuning | 300 | about 75 | A4 at 1e10: 0.246 h a run |
| 0a main | 2,880 | about 340 | A4 128 (10.1 + 118.3), `a4_noread` taken as A4, `trees_ro` 81 (8.9 + 72.5), per 960 runs |
| 0b | 480 | 200–350§ | A1 took a median 1.3 h on 227_cpu_small for 500k evaluations (progress.md, 11 November); most sets are far smaller |
| 1 control | 375 | 100–200§ | about 7,000 training days a location‡; 1e11 units a run |
| 1 main | 1,950 (65 × 3 GP arms × 10) | 800–1,400§ | the same |

- **Stage 0: about 620–770 CPU-hours; I would allow 1,300.** Stage 1: about 900–1,600§; allow 2,500. Stage 1's figures are fixed only after one timed test element on real data.
- **Build (Opus, from this plan, with tests and an independent review).**
  - Stage 0, about two days: `a4_noread` (A4's class with window 0 and all trees reading the inputs), its tuning ranges, a per-case budget for SRBench tasks, the rule script. Seven sets are fetched with `pmlb`.
  - Stage 1, about a week: loader with the seal, feature table, recursive forecast, indices, baselines, simulator, report with the marks.
- Existing arms, the counter and all screening configs stay byte-identical. A4, A1 and `trees_ro` must reproduce one existing run each.
- **CERES**: under the rules in `~/code/GP_STATUS.md`. Committed scripts, `qstat` first, test elements for each new kind of job, `-tc` at most 60, 200 running in total, every submission in `collection.md`.

## 5. Novelty risk (from memory, unverified)

- A4 is Zhang et al.'s MMTGP (TEVC 2024), not ours. Evolved features under a fitted linear model are well known: MRGP (Arnaldo et al. 2014‡), FEAT (La Cava et al. 2019‡), M3GP/M4GP‡, FFX‡, Evolutionary Forest/SR-Forest‡, and Keijzer's linear scaling as the one-feature case‡. `docs/lit-check.md` covers MMTGP only; none of the others is in it.
- So there is **no method novelty to claim**. What could be new: the controlled attribution of the gain (Stage 0), and the first GP entry in the 65-location temperature comparison under a sealed test with a planted control (Stage 1).
- To check before any paper: those six methods and what each already shows on SRBench; whether MMTGP's paper has the no-reads ablation (it would pre-empt 0a); GP or symbolic regression for temperature derivatives since IJF 2017; whether FEAT or MRGP should be a Stage 1 baseline (a build, with a fairness question).

## 6. Predictions (recorded before any run)

- R0a, A4 beats `a4_noread` on at least 24 of 48: about three in four. Depth-2 trees without reads should fail above L = 1.
- R0b passes: about two in five. Part (i) is the hard one; our A1 is already near EPLEX on these sets.
- Control marks met: about three in five.
- If Stage 1 runs: T1 about one in two; T2 about one in three; both about one in five.
- Overall, a full positive result is roughly one chance in ten. Stage 0 is the cheap filter and is worth running for the write-up either way.

## For Michael to approve or change

1. **Stage 0 as written** (3,660 runs, about 620–770 CPU-hours, allow 1,300), with R0a and R0b. Proposed: yes.
2. **Fresh instance 1 and seeds 10–19 for 0a**, rerunning A4 and `trees_ro`. Alternative: add `a4_noread` to the existing instance-0 grid (960 runs fewer, but a third reading of the same tasks). Proposed: fresh.
3. **The twelve public sets.** Proposed: as listed, with the disclosure above.
4. **Data.** Proposed: (a), the 2026 paper's files and split dates, supplied by Michael. If (b), Michael checks the NOAA and ECA&D terms first.
5. **Target.** Proposed: next-day DAT on the paper's features, recursive. Alternative: the residual after trend and seasonality, which is cleaner for GP but leaves the paper's tables.
6. **Sealing.** Proposed: 15 development and 50 sealed locations, one opening.
7. **No GP tuning on temperature.** Alternative: 20 configurations per arm on three development locations (about 900 more runs).
8. **Marks T1 and T2**, with CAT error on the mid-90-day window as the primary measure and the best baseline named from the development locations. Proposed: as written.
9. **Control marks**: null clean, and half the gain recovered at the 5% plant on 12 of 15. Proposed: as written.
10. **Rainfall.** SMGP and Decomposition GP are not baselines here. A rainfall arm would be a separate plan. Proposed: leave out.
11. **Go-ahead** to build Stage 0 (Opus) and, after review, to submit (Sonnet). Stage 1 waits for R0b and a second yes.
