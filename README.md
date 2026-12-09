# gp-quantum-bottleneck-unet

Code, data tables and per-image results for the study **"Quantum bottleneck or angle encoding? Controlled comparisons, a positive control and slot design in U-Net mammographic mass segmentation."** (Version v2.4.0. Versions up to v2.1.0 accompany the earlier three-seed analysis of the same experiment.)

A simulated 4-qubit, 2-layer parameterized quantum circuit is placed in the bottleneck slot of a U-Net in two ways:

- **global (G):** one 4-value code per image (global average pooling), and
- **patch-wise (P):** one 4-value code per cell of a 4 × 4 grid, with one shared set of circuit weights.

At each placement the circuit (Q) is compared with a classical Dense(4, tanh) layer (Cl) and a trigonometric layer tanh(A cos(πx/2 + φ)) (Tr), both with the same number of effective weights, and with an identity mapping (Id) in the same slot. Two classical reference models are trained as well: a U-Net with an uncompressed bottleneck (`full`) and a wider classical U-Net (`unet`). The hybrid and `full` models use dropout (0.1–0.3); `unet` has no dropout.

The lesion position and scale are randomized within each ROI crop. Models are trained on CBIS-DDSM mass ROIs with patient-level five-fold cross-validation, five seeds and two learning-rate schedules (450 runs) and tested without fine-tuning on a frozen CBIS-DDSM cohort of other patients and on DMID, CSAW-S and CDD-CESM. The study grew in five stages, as described in the manuscript: (1) circuit, Dense(4) and identity models with seeds 0–2 (v2.0–v2.1); (2) the trigonometric control and the frozen cohort (`protocols/PROTOCOL_stage2_trigonometric_and_frozen.txt`); (3) the extension to seeds 3–4 and two further external sets, fixed in `protocols/PROTOCOL_five_seed_extension.txt` before any of its runs was trained, with one amendment recorded before any evaluation; (4) and (5) the additional experiments with trained blocks, whose files are labelled `stage3` and `stage4` (see below). Code-replacement tests (mean training code, another training image's code) measure how sensitive each network is to its bottleneck code; they do not show how the code is used.

## Data

Only public, de-identified datasets are used. **No images are included in this repository.**

- **CBIS-DDSM** is available from The Cancer Imaging Archive. Notebook 11 downloads it through the public TCIA API.
- **DMID** (Digital Mammography Dataset for Breast Cancer Diagnosis Research) is available from its authors' figshare record. Notebooks 11 and 18b–18d download it.
- **CSAW-S** (test set) is available from Zenodo (record 4030660); notebook 29 builds the lesion crops. Its per-image scores are not included in this repository; the aggregated results are.
- **CDD-CESM** (low-energy images) is available from The Cancer Imaging Archive (CC BY 4.0); notebook 29b builds the lesion inventory and crops.
- The **frozen CBIS-DDSM cohort** (400 ROIs of 218 patients outside the study) is selected and cropped by notebook 25.

| File | Content |
| --- | --- |
| `data/cbis_folds_randomized_crops.csv` | The 400 CBIS-DDSM mass ROIs (208 patients): patient-level fold (0–4) and the parameters of every randomized crop (crop side, scale, shift, padding, mask fraction) |
| `data/cbis_case_descriptors.csv` | Public case descriptors of all 1,696 CBIS-DDSM mass ROIs; `selected` marks the 400 used |
| `data/dmid_records.csv` | All 348 listed DMID masses with coordinates: assigned mask components under the corrected (competitive) rule, status (retained, duplicate, skipped), crop parameters, and the assignment under the original rule for comparison |
| `data/dmid_uncertain_records.csv` | The 24 retained DMID records judged uncertain after visual review, with the reason |
| `data/dmid_duplicates.csv` | Records removed as duplicates (identical full-resolution component set) and the retained record |
| `data/dmid_records_original_rule.csv` | DMID crop list under the original assignment rule (310 records, 291 retained) |

## Results

| File | Content |
| --- | --- |
| `results/per_image_results.csv.gz` | Per-image results of all 190 runs on CBIS-DDSM (own test fold) and on DMID (301 crops, corrected rule): Dice, IoU, HD95, and Dice after code replacement (`dice_const`, `dice_swap0`–`dice_swap9`). Full precision (notebook 22); all statistics are computed from this file |
| `results/per_image_results_original_rule.csv.gz` | Same, with DMID scored under the original assignment rule (291 crops) |
| `results/no_network_baselines*.csv` | Mean-mask and centered-disc baselines without a network (main cohort, original rule, without uncertain records) |
| `results/run_records.csv` | One row per run: epochs, best epoch, training time, GPU, learning-rate history summary, gradient audit of the circuit weights |
| `results/train_val_soft_dice.csv` | Train and validation soft Dice of every run, both measured in inference mode |
| `results/finite_shots_per_image.csv.gz` | Finite-shot evaluation of the 60 circuit runs (notebook 23): per-image Dice with exact expectation values and with 100, 1,000 and 10,000 shots (three draws each), share of flipped pixels and mean absolute probability change |
| `results/replacement_v2_per_image.csv.gz` | Code-replacement tests under the fixed-donor protocol (notebook 24; 180 hybrid runs, 68,580 rows): Dice with the normal code recomputed in the same evaluation (`dice`), with the exact mean of the 240 training codes (`dice_const`) and with ten fixed donors (`dice_swap0`–`dice_swap9`), share of flipped pixels and mean absolute probability change. These values are used for Table 8 and Fig. 6 |
| `results/finite_shots_joint_per_image.csv.gz` | Finite-shot evaluation with joint sampling of the four measured qubits from common bitstrings (notebook 24), same layout as `finite_shots_per_image.csv.gz` |
| `results/stats/` | Output of the analysis scripts (contrasts, Holm-adjusted p-values, code-replacement tests, sensitivity analyses) |

Column codes: `set` / `schedule` = learning-rate schedule (`train`: reduce on training loss, primary; `val`: reduce on validation loss); `model` = `g_q`, `g_cl`, `g_id`, `p_q`, `p_cl`, `p_id` (placement_block), `full`, `unet`; `dataset` = `CBIS` or `DMID`.

## Results of the five-seed extension (v2.2.0)

| File | Content |
| --- | --- |
| `results/five_seed/per_image/rev5_cbis_per_image.csv.gz` | All 450 runs on their own CBIS-DDSM test fold: Dice, IoU, HD95; for the bottleneck runs Dice after code replacement (`dice_const`, `dice_swap` = mean of ten draws) |
| `results/five_seed/per_image/rev5_dmid_per_image.csv.gz` | All 450 runs on the 301 DMID crops (per fold model) |
| `results/five_seed/per_image/rev5_frozen_per_image.part*.csv.gz` | All 450 runs on the frozen CBIS-DDSM cohort (split into parts) |
| `results/five_seed/per_image/rev5_cddcesm_per_image.part*.csv.gz` | All 450 runs on the 464 CDD-CESM lesions (split into parts) |
| `results/five_seed/per_image/rev5_replace_per_image.part*.csv.gz` | Code replacement of the 160 new bottleneck runs (seeds 3–4) on CBIS-DDSM and DMID |
| `results/stage2/` | Stage 2: frozen-cohort predictions of seeds 0–2, code replacement of the trigonometric runs, stage-2 contrasts |
| `results/five_seed/stats/rev5_contrasts.csv` | All prespecified contrasts (every set, schedule and reference), seed-block, leave-one-seed-out and independent-seed analyses |
| `results/five_seed/stats/rev5_levels.csv` | Model levels with 95% CI, median HD95 and empty-prediction rate per set and schedule |
| `results/five_seed/stats/rev5_cbis_drops.csv`, `rev5_dmid_drops.csv` | Code-replacement drops with five seeds |
| `results/five_seed/stats/rev5_contrasts_without_fold0.csv` | Five-seed contrasts without fold 0 (CBIS-DDSM folds 1–4; DMID without the fold-0 models; `analysis/five_seed_without_fold0.py`) |
| `results/five_seed/additional/` | Additional analyses (not prespecified): circuit function class and entanglement (`A_*`), noisy re-evaluation (`B_*`), training dynamics and seed variability (`C_*`), weight change from initialization (`D_weight_change.csv`) |

Scripts: `analysis/five_seed_statistics.py` (prespecified analysis), `analysis/five_seed_code_replacement.py`, `analysis/five_seed_additional.py`, `analysis/stage2_analysis.py`. Notebooks 25–36 produce the stage-2 and five-seed runs and tables (25 frozen cohort, 26 inference checks, 27/30 training, 28/31 evaluation, 29/29b external crops, 32 initialization audit, 33 additional analyses, 34 weight-change audit, 35 statistics on Drive, 36 export of large tables). Without the CSAW-S table, `five_seed_statistics.py` skips CSAW-S, and the bootstrap draws of the following set (CDD-CESM) then differ from the released `rev5_contrasts.csv`, which was computed with all sets.

## Results of the additional experiments (v2.3.0)

Two further stages were added after the five-seed analysis, each written down in `protocols/` before any of its runs was trained (primary learning-rate schedule only; 410 runs):

- **Stage 3** (`protocols/PROTOCOL_stage3_additional_experiments.txt`, 190 runs): **E1** faster-learning block (every weight of the 4 → 4 block stored as v = θ/100 and used as θ = 100 v, so the block learns with a 100-fold effective learning rate; circuit, Dense(4) and trigonometric blocks; seeds 0–2) and **E2** trigonometric and identity controls that start from the initial weights of the circuit model in every shared layer (seeds 0–4).
- **Stage 4** (`protocols/PROTOCOL_stage4_additional_experiments.txt`, 220 runs): **E3** block learning-rate factor (10, 30 or 100) chosen per block on the validation loss of seed 0 (`results/additional_experiments/E3_selection.json`), then seeds 1–2 of the selected blocks; **E1+** seeds 3–4 of the six E1 models; **E4** wider angle encoding πc instead of (π/2)c for the circuit and trigonometric blocks (seeds 0–2).

| File | Content |
| --- | --- |
| `results/additional_experiments/per_image/stage3_*_per_image.csv.gz` | The 190 stage-3 runs on their own CBIS-DDSM test fold (`cbis`: Dice, IoU, HD95, Dice after code replacement), on the frozen CBIS-DDSM cohort, DMID and CDD-CESM (every fold model) |
| `results/additional_experiments/per_image/stage4_*_per_image.csv.gz` | The same for the 220 stage-4 runs |
| `results/additional_experiments/E3_selection.json` | Mean best validation loss of each block at factors 10, 30 and 100 (seed 0) and the selected factor |
| `results/additional_experiments/stage3_weight_change.csv`, `stage4_weight_change.csv` | Change of the block and its neighbouring layers from initialization to the saved weights, shared-initialization check and block scale of every run |
| `results/additional_experiments/stage4_angle_spread.csv` | Spread of the encoded rotation angles of the circuit models (factor-100 and πc models, CBIS-DDSM crops) |
| `results/additional_experiments/stats/stage3_contrasts.csv`, `stage4_contrasts.csv` | All prespecified contrasts (main families with Holm-adjusted p-values and descriptive contrasts) per test set and reference |
| `results/additional_experiments/stats/stage3_levels.csv`, `stage4_levels.csv` | Model levels with 95% CI, median HD95 and empty-prediction rate per test set |
| `results/additional_experiments/stats/stage3_extra.csv` | Additional analyses of E1, not prespecified (per seed, leaving out one seed, trigonometric learning-rate effect) |

Scripts: `analysis/additional_experiments.py` (prespecified analyses of both stages; the estimator of `five_seed_statistics.py`) and `analysis/additional_experiments_extra.py` (additional analyses of E1). Model code: `src/qseg2_stage3.py`, `src/qseg2_stage4.py`; runners `src/p2_run_stage3.py`, `src/p2_run_stage4.py`; pre-flight checks of the new models `src/check_stage3.py`, `src/check_stage4b.py` (the notebooks write these files to the Drive code folder themselves). Notebooks: 37 (stage-3 training, two sessions), 38 (stage-3 evaluation), 39 (stage-4 training, two sessions), 40 (stage-4 evaluation). All stage-3 and stage-4 runs were trained on NVIDIA T4 GPUs (the training notebooks stop on any other GPU). The stage-4 runs were evaluated on an NVIDIA L4 GPU (inference only); re-scoring the CBIS-DDSM test fold of one run per model reproduced the Dice stored at training time within 0.003.

`additional_experiments.py` reproduces every value of the released `stage3_contrasts.csv`, `stage4_contrasts.csv` and level tables exactly when the CSAW-S per-image scores are present. They are not part of the release; without them the CSAW-S rows are skipped and the bootstrap draws of CDD-CESM differ from the released tables. CBIS-DDSM, the frozen cohort and DMID are reproduced exactly from the released files. In `additional_experiments_extra.py` the point estimates are exact, and CI limits can differ from Supplementary Material Tables S29–S30 by up to 0.002 (different order of the bootstrap draws).

## Repository layout

```
src/qseg/          shared package: conv blocks, circuit layer, state-vector simulator,
                   loss, metrics, augmentation, training loop
src/qseg2.py       global/patch-wise bottlenecks, controls, code-replacement layer, CV runner
src/qseg2_stage3.py, src/qseg2_stage4.py
                   models of the additional experiments (faster-learning block, shared initialization,
                   per-block learning rate, wider angle encoding)
notebooks/         Colab notebooks of the reported study, in run order (see below)
analysis/          statistics (crossed hierarchical bootstrap, Holm correction)
protocols/         written analysis plans with their time stamps
figures/           figure scripts
data/              folds, crop parameters, DMID reference records
results/           per-image results of all runs and the statistics
preliminary/       earlier pipeline with mask-centered crops (preliminary analysis; not the reported experiment)
```

## How to run

**Training and evaluation (Google Colab).** Create `MyDrive/quantum-placement/code/` on Google Drive and copy `src/qseg/` and `src/qseg2.py` into it. Then run the notebooks in this order. Every notebook can be resumed; finished runs are skipped.

| Notebook | Purpose | Runtime |
| --- | --- | --- |
| `11_randomized_crops` | Download CBIS-DDSM and DMID, make the randomized ROI crops, compute the no-network baselines | CPU |
| `12_pilot` | Pilot on fold 0, seed 0 (learning-rate schedule choice); not part of the 190 runs | T4 GPU |
| `13_train_session_A`, `13_train_session_B` | Train the 190 runs (two copies can run at the same time) | T4 GPU |
| `14_evaluation` | Evaluate every run in-domain and on DMID, including the code-replacement tests | T4 GPU |
| `15_quick_table`, `16_slim_export`, `17_run_records` | Summary table, compact per-image table, run records | CPU |
| `18b_dmid_audit_fullres` / `18c_dmid_audit_lowmem`, `18d_dmid_sheets` | Full-resolution DMID reference audit and overlay sheets (no model output); CBIS-DDSM descriptors | CPU |
| `18_dmid_audit_sheets` | Overlay sheets of the 256 × 256 DMID crops | CPU |
| `19_matched_train_val_dice` | Train and validation soft Dice under the same (inference) conditions | T4 GPU |
| `20_dmid_corrected_rescore` | Corrected DMID reference assignment and re-scoring of all saved models (no retraining) | T4 GPU |
| `21_dmid_corrected_baselines` | No-network baselines on the corrected DMID cohort | CPU |
| `22_full_precision_export` | Re-exports the per-image results of notebooks 14 and 20 without rounding (the compact exports of notebooks 16 and 20 round to four decimals; they are not used for the statistics) | CPU |
| `23_finite_shot_evaluation` | Re-evaluates the 60 trained circuit models with finite-shot estimates of the circuit outputs (binomial sampling, 100 / 1,000 / 10,000 shots, three draws; no retraining) | T4 GPU |
| `24_first_stage_additional_analyses` | (A) code-replacement tests under the fixed-donor protocol for all 180 hybrid runs; (B) finite-shot evaluation with joint bitstring sampling; (C) prediction examples (Supplementary Fig. S1). No retraining | T4 GPU |

**Statistics (any computer, from the repository root).**

```
python analysis/hierarchical_stats.py                       # main contrasts, model summaries, code-replacement drops
python analysis/additional_analyses.py                      # interaction, between-setting changes, collapsed run, seeds
python analysis/fold0_sensitivity.py                        # all contrasts without fold 0, both schedules
python analysis/severing_tests.py                           # code-replacement tests, original donor scheme (development; Suppl. Table S5 comparison)
python analysis/replacement_v2.py                           # code-replacement tests, fixed-donor protocol (Table 8, Fig. 6, Suppl. Table S5)
python analysis/finite_shots.py                             # finite-shot evaluation of the circuit models
python analysis/finite_shots.py --joint                     # the same with joint bitstring sampling
python analysis/hierarchical_stats.py --exclude-uncertain --out results/stats_excl_uncertain
python analysis/hierarchical_stats.py --results results/per_image_results_original_rule.csv.gz --out results/stats_original_rule
python figures/figs_results.py                              # Figs. 4-6 (Fig. 3 needs the crop QC grid from notebook 11)
```

The bootstrap uses 10,000 replicates with a fixed random seed, so the statistics are reproduced exactly from the per-image results. p-values are approximate bootstrap p-values (twice the smaller share of replicates on either side of zero, floor 1/10,000); Holm correction is applied within each family (nine model contrasts, or twelve code-replacement tests, per schedule and dataset; the eight seed-0 comparisons with the reference models per dataset).

**Collapsed-run sensitivity analysis.** The collapsed run (primary schedule, global identity, fold 0, seed 1) is kept in all main analyses. Its sensitivity analysis removes the run from **both** models of every contrast (`additional_analyses.py`, rows `collapsed run removed (paired)` in `additional_analyses.csv`). This is the only collapsed-run exclusion in the release.

**Code-replacement protocol (fixed-donor, used in the paper).** For each fold the bank holds the bottleneck codes of all 240 unique training images. The constant test uses their exact mean (per 4 × 4 cell for the patch-wise models). Swap draw `r` (0–9) of test case `case_id` uses the training image with index `default_rng(int(md5(f"{case_id}|{r}")[:8], 16)).integers(240)` in the sorted list of the fold's training identifiers. Donors therefore do not depend on activations, batch size or image order, and are the same for every model and seed of a fold, which allows paired comparisons of the drops between models (exploratory, `replacement_v2_drop_contrasts.csv`). Replacement CIs are conditional on these fixed donors; the draw-to-draw spread is in `replacement_v2_tests.csv` (`draw_sd`).

**Original donor scheme (development; kept for comparison).** In `Sever` (src/qseg2.py, notebooks 14 and 20) the bank was 256 codes sampled with replacement from the training images, and the bank index of each test image came from a stateless generator seeded by a fixed constant and the sum of the absolute codes of the batch. These values remain in `per_image_results.csv.gz` (`dice_const`, `dice_swap*`). The two schemes differ by at most 0.012 in any mean drop, with no change in Holm-significant status (`replacement_v2_vs_v1.csv`).

### Where each result comes from

**Journal manuscript.** The submitted manuscript is a shorter version of the study. Its items map to the files of this release as follows (Supplementary Material 1 has the same correspondence on its first page).

| Manuscript item | Script | Output (`results/`) |
| --- | --- | --- |
| Table 2 (datasets) | — | `data/cbis_folds_randomized_crops.csv`, `data/dmid_records.csv` |
| Table 3, Fig. 5 (model levels, five seeds) | `five_seed_statistics.py` | `five_seed/stats/rev5_levels.csv` |
| Fig. 6 (block contrasts of the main runs) | `five_seed_statistics.py` | `five_seed/stats/rev5_contrasts.csv` |
| Fig. 7 (code replacement) | `five_seed_code_replacement.py` | `five_seed/stats/rev5_cbis_drops.csv`, `rev5_dmid_drops.csv` |
| Table 4, main runs | `five_seed_additional.py` | `five_seed/additional/A_*.csv` |
| Table 4, after training (A1, A4) | `trained_circuit_function.py` | `additional_experiments/trained_circuit_function.csv` (input: `additional_experiments/trained_circuit_codes/`) |
| Table 5 (trained blocks A1 to A4) | `additional_experiments.py` | `additional_experiments/stats/stage3_contrasts.csv`, `stage4_contrasts.csv` |
| Table 5, rows Tr vs D (descriptive) | `trig_vs_dense.py` | `additional_experiments/stats/trig_vs_dense.csv` |
| Section 4.6 (seeds, shots and noise) | `finite_shots.py`, `five_seed_additional.py` | `stats/finite_shots_*.csv`, `five_seed/additional/B_*.csv`, `C_*.csv` |
| Section 4.7, Table 6 (computational cost): weights, epochs and training time | `compute_cost.py` | `stats/train_cost.csv` (input: `run_records.csv`) |
| Section 4.7, Table 6: inference time on one T4 (random inputs, no data) | notebook `41_compute_cost` | `compute_cost/inference_ms.csv` |
| Supplementary Material 3 (all result tables) | the scripts above | the files above |

The experiments with trained blocks A1, A2, A3 and A4 of the manuscript are E1 (E1+ with five seeds), E2, E3 and E4 in this repository.

**Extended report.** The table below uses the section, table and figure numbers of the extended report of the same study, which Supplementary Materials 1 and 2 cite.


| Manuscript item | Script | Output (`results/`) |
| --- | --- | --- |
| Table 2 (cohorts) | — | `data/cbis_case_descriptors.csv`, `data/dmid_records.csv` |
| Tables IV, V; Fig. 4 | `hierarchical_stats.py` | `stats/summary_models.csv`, `stats/external_drop.csv`, `no_network_baselines.csv`; empty rates and HD95 from `per_image_results.csv.gz` |
| Comparisons with full and unet (Section 4.1) | `hierarchical_stats.py` | `stats/contrasts_vs_reference_seed0.csv` |
| Tables VI, VII; Fig. 5 | `hierarchical_stats.py` | `stats/contrasts.csv` |
| Rows "without the collapsed run" (Tables VI, VII); Suppl. Table S8 | `additional_analyses.py` | `stats/additional_analyses.csv` (`collapsed run removed (paired)`) |
| Table 8; Fig. 6; Suppl. Table S5 | `replacement_v2.py`; `figures/figs_results.py` | `stats/replacement_v2_tests.csv`, `stats/replacement_v2_distribution.csv`, `stats/replacement_v2_drop_contrasts.csv`, `stats/replacement_v2_vs_v1.csv` |
| Section 4.6; Suppl. Table S10 (training dynamics) | — | `run_records.csv`, `train_val_soft_dice.csv` |
| Suppl. Table S2 (DMID reference, three cohorts) | `hierarchical_stats.py` (main, `--results …original_rule…`, `--exclude-uncertain`) | `stats/`, `stats_original_rule/`, `stats_excl_uncertain/` |
| Suppl. Table S3 (development history) | — | `preliminary/`, notebooks 11–24 |
| Suppl. Table S4 (without fold 0) | `fold0_sensitivity.py` | `stats/fold0_excluded_both_schedules.csv` |
| Suppl. Table S6 (exact p-values) | `hierarchical_stats.py`, `replacement_v2.py` | `stats/contrasts.csv`, `stats/replacement_v2_tests.csv` |
| Suppl. Table S7 (seed-specific and per-run) | `additional_analyses.py`, `hierarchical_stats.py` | `stats/seed_contrasts.csv`, `stats/per_run_contrasts.csv` |
| Suppl. Table S9 (changes between settings) | `additional_analyses.py` | `stats/additional_analyses.csv` (`schedule change …`, `dataset change …`) |
| Section 4.7; Suppl. Table S11 (finite shots) | `finite_shots.py` | `stats/finite_shots_drop.csv`, `stats/finite_shots_contrasts.csv`, `stats/finite_shots_exact_check.csv` |
| Section 4.7; Suppl. Table S12 (joint sampling) | `finite_shots.py --joint` | `stats/finite_shots_joint_*.csv` |
| Suppl. Fig. S1 (prediction examples) | notebook 24, cell 5 | figure and case list written by the notebook |

### Levels of reproduction

1. **Statistics, tables and figures from the released per-image results** (any computer, minutes): the commands above. The bootstrap is seeded, so every reported estimate, CI and p-value is reproduced exactly.
2. **Inference from trained models** (notebooks 14, 20, 23, 24; T4 GPU): needs the saved checkpoints. The 190 checkpoints are not included in the release because of their size; they are retained by the author and are available on request. GPU inference is not bit-reproducible, so re-scored Dice values can differ from the released ones in the third or fourth decimal (the notebooks report this difference).
3. **Retraining** (notebooks 11–13; 5 to 28 minutes per run, about 43 GPU hours for all 190 runs on T4 or L4 GPUs, from `run_records.csv`): reproduces the experiment but not the exact weights, because GPU training is not deterministic.

## Changes in v2.5.1

- Post hoc control of the false discovery rate (Benjamini and Hochberg, 5%) across all 180 contrasts of the circuit with a dense, trigonometric or identity block, over the experiments and the five test sets. It uses only existing results: `analysis/fdr_circuit_contrasts.py`, run as `python analysis/fdr_circuit_contrasts.py results results/posthoc_fdr`, writes `results/posthoc_fdr/fdr_circuit_contrasts.csv` and the source of Supplementary Table S3.8. Eleven contrasts had q below 0.05. No training run was added.

## Changes in v2.5.0

- Results of stage 9 (positive control with blocks that train, slot learning rate x100; 50 runs, seeds 5 to 9): per-image tables of the CBIS-DDSM folds, the second cohort, DMID and CDD-CESM, contrasts and levels (`results/p2_stage9/stats/`, from `analysis/stage9_analysis.py`) and the block weight audit (`results/p2_stage9/stage9_weight_change.csv`). The control was not detected on the CBIS-DDSM folds.
- `analysis/claim_check_p2.py` checks the stage-9 claims of the manuscript.
- Fig. 1 source with 1,450 runs.
- CSAW-S per-image scores are no longer tracked. Version 2.4.0 included `results/p2_stage8/stage8_csaws_per_image.csv.gz` by mistake, although this README said that CSAW-S per-image scores are not redistributed; the file was removed from the current version.

## Changes in v2.4.0

- Stages 6 to 8 of the experiments, each with a protocol written before its runs (`protocols/`): stage 6 (seed-wave retraining, five-seed A3 and A4, empty-slot control), stage 7 (fresh-seed tuned comparison A5 and the trigonometric block with a constant term) and stage 8 (circuit without CNOT gates, positive and handicapped controls, residual slot; 175 runs).
- Results of stage 8: per-image tables of the CBIS-DDSM folds, the second cohort, DMID and CDD-CESM, contrasts, levels and the block weight audit (`results/p2_stage8/`). CSAW-S per-image scores are not redistributed.
- Stage 9 (positive control with blocks that train, slot learning rate x100): protocol, code, notebooks 48 and 49 and the analysis script, all committed before any stage-9 run. Results will follow in a later version.
- `analysis/claim_check_p2.py` checks the claims of the manuscript against the result files.
- Fig. 1 source with 1,400 runs; title of the study as in the manuscript.

## Changes in v2.3.2

- README: study title of the journal manuscript; correspondence of manuscript items with scripts and result files; environment section states the training GPU (T4) and the evaluation GPU of the stage-4 runs (L4) separately.
- `analysis/trained_circuit_function.py` with its inputs (`results/additional_experiments/trained_circuit_codes/`, codes entering the trained global circuits of A1 and A4 for all 400 CBIS-DDSM crops) and output (`trained_circuit_function.csv`): what the trained circuits compute (manuscript Table 4).
- `analysis/trig_vs_dense.py` and `results/additional_experiments/stats/trig_vs_dense.csv`: descriptive trigonometric versus Dense(4) contrasts (manuscript Table 5).
- `analysis/compute_cost.py` with `results/stats/train_cost.csv`, and notebook `41_compute_cost` with `results/compute_cost/inference_ms.csv`: weights, training time and inference time of each model (manuscript Section 4.7, Table 6).
- `CITATION.cff`: DOI set to the concept DOI of the archive (10.5281/zenodo.23509729), which always resolves to the latest version.
- No earlier code, data or result changed.

## Related manuscripts

- S. Parii, A. Iqbal, R. Ashraf, F. Aadil. Does a quantum bottleneck help a U-Net segment mammograms? Controlled comparisons with parameter-matched classical layers. Under review (whole-breast segmentation; different network and data).
- S. Parii, A. Tujammal, A. Iqbal, R. Ashraf, F. Aadil. Does a quantum bottleneck help breast ultrasound lesion segmentation? A prespecified comparison with classical layers of the same size. In preparation.

## Changes in v2.3.1

- README: study title and description of the five stages aligned with the manuscript; table numbers given in the manuscript's numbering (Table 2, Table 8). No code, data or results changed.

## Changes in v2.3.0

- Additional experiments, stages 3 and 4 (410 runs), prespecified in `protocols/PROTOCOL_stage3_additional_experiments.txt` and `protocols/PROTOCOL_stage4_additional_experiments.txt`: model code, runners and pre-flight checks (`src/`), notebooks 37–40, per-image results, block weight change, angle spread and statistics (`results/additional_experiments/`), analysis scripts (`analysis/additional_experiments*.py`).

## Changes in v2.2.0 (released as part of v2.3.0)

- Trigonometric control (`src/qseg2_rev4.py`), frozen CBIS-DDSM cohort and inference checks (notebooks 25–28).
- Five-seed extension and two further external test sets (CSAW-S, CDD-CESM), prespecified in `protocols/` (notebooks 29–31).
- Initialization audit, additional analyses of the circuit function class, entanglement, noise, training dynamics and weight change (notebooks 32–34).
- Statistics of the five-seed extension and released result tables (notebook 35, `analysis/five_seed_*.py`, `results/five_seed/`).
- Holm correction of the circuit − trigonometric contrasts over the four contrasts of each test set (both placements and schedules), as written in the protocol.
- Five-seed contrasts without fold 0 (`analysis/five_seed_without_fold0.py`).
- Notebook 24 renamed to `24_first_stage_additional_analyses.ipynb` (content unchanged).

## Changes in v2.1.0

- Code-replacement tests under a fixed-donor protocol (all 240 training codes, exact mean, fixed hash-based donors shared by all models and seeds of a fold): notebook 24, `analysis/replacement_v2.py`, `results/replacement_v2_per_image.csv.gz`. These replace the original-scheme values in Table 8 and Fig. 6; the original values are kept for comparison.
- Finite-shot evaluation with joint bitstring sampling (`finite_shots.py --joint`, `results/finite_shots_joint_per_image.csv.gz`).
- Prediction-example figure (notebook 24).
- Preliminary notebook `02d_sensitivity_lr_train_seeds12` (training-loss schedule, seeds 1 and 2, of the earlier experiment), so that the full development history is archived.
- Mapping of results to the manuscript and supplement updated; reproduction levels documented.

## Changes in v2.0.2

- Finite-shot evaluation of the trained circuit models (notebook 23, `analysis/finite_shots.py`, `results/finite_shots_per_image.csv.gz`). The circuit outputs are replaced by binomial N-shot estimates (N = 100, 1,000, 10,000; qubits sampled independently; no hardware noise; no retraining). The exact predictions are recomputed in the same notebook; they agree with the stored per-image Dice to within 0.006 (floating-point differences between evaluation sessions).

## Changes in v2.0.1

- Per-image results are released at full precision (notebook 22) and all statistics were regenerated from them (compared with the earlier four-decimal files, estimates and CI limits changed by at most 0.0002 and p-values by at most 0.0014; no resolved or Holm-significant status changed).
- The earlier one-sided exclusion of the collapsed run in `hierarchical_stats.py` was removed; the paired analysis in `additional_analyses.py` is the only collapsed-run exclusion.
- Documentation of the code-replacement draws (above and in `Sever`).

## Environment

All reported runs were trained with TensorFlow 2.21.0 on NVIDIA T4 GPUs in Google Colab; the stage-4 runs were evaluated on an NVIDIA L4 GPU (inference only, see above). The quantum circuit is simulated exactly as a state vector inside TensorFlow; notebook 23 adds a finite-shot readout at test time only. See `requirements.txt` for the other packages. The statistics in `results/stats/` were regenerated with Python 3.13, NumPy 2.5, pandas 3.0 and SciPy 1.18; the analysis scripts use only NumPy and pandas operations that are stable across these versions.

## License

MIT, see `LICENSE`.

## Audit changes (1 Dec 2026, independent code audit)

No change to models, training, evaluation or released results. All 74 released statistics tables were regenerated from the
released per-image files and matched exactly (CSAW-S scores supplied separately).

- `analysis/stage6_analysis.py`, `analysis/five_seed_statistics.py`, `analysis/additional_experiments.py`: optional
  environment variable `QSEG_RNG_PER_SET=1` gives every test set its own bootstrap generator, so the intervals of one set no longer
  depend on which other sets are present (e.g. CDD-CESM changed when the CSAW-S table was added). Without the variable the scripts
  reproduce the released tables exactly.
- `analysis/dense_comparator.py`: the `seeds` column is written as `0-4` / `0-2`; before, `01234` was read back as `1234`.
- Stage 6 (W, A3+, A4+, PC; 190 runs; `protocols/PROTOCOL_stage6_prespecified.txt`): model code `src/qseg2_stage6.py`, runner
  `src/p2_run_stage6.py`, per-image tables `results/p2_stage6/stage6_*_per_image.csv.gz`, statistics
  `python analysis/stage6_analysis.py results/five_seed/per_image results/additional_experiments/per_image results/p2_stage6 results/p2_stage6/stats`.
  The stage-6 statistics in `results/p2_stage6/stats/` were recomputed on 1 Dec 2026 with the CSAW-S tables, as the stage-6
  protocol requires; an earlier version without CSAW-S differed only in one borderline CDD-CESM verdict (W, original seeds 0-2,
  G:Q - G:D: equivalent without CSAW-S, inconclusive with it). CSAW-S per-image scores are not public, so without them the
  CSAW-S rows are skipped and the CDD-CESM draws differ.
- The source of the manuscript's pipeline figure (Fig. 1) is now in `figures/source/` (HTML + Playwright render script).
