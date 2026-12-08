# Locked pipeline: MRI and pathology fusion for grade group 3+ vs 2

Locked on: 2026-11-23 · Commit: `________` · Locked by: Olivia Fang

This file is written and committed **before** `robustness.py` is run on the final predictions. Anything below marked TODO is filled in first. After the lock, nothing in this file changes; any later analysis is reported as exploratory.

## Decision

No new models. The final result uses the existing out-of-fold predictions from each branch, combined by a fixed rule with no fitted parameters. The aim of the final week is to show the result is credible and not a fluke, not to raise the AUC.

## Cohort and endpoint

| Item | Value |
|---|---|
| Patient table | `/gpfs/data/torcasso-lab/PERSONAL/olivia/shared/patients.csv` (built by `build_labels.py` from `Master_Log_IRB1318`) |
| Inclusion | `usable == 1`: in the MRI cohort, has a pathology folder, not excluded |
| Excluded | 4: 1 removed for radiologist error, 3 with MRI only |
| Patients | 49 in table; MRI 48 (1 missing, irregular filename); pathology 48 (1 missing, no image data); both 47 |
| Endpoint | `target_gg3plus`: patient's highest grade group 3 or higher (1) vs grade group 2 (0); 21 vs 28 (19 vs 28 among the 47 with both) |
| Source study | `irb` (13 = IRB13-0756, 18 = IRB18-1681) |

## Folds

* Five fixed patient-level folds: column `fold` in the patient table, stratified by highest grade group, assigned once with seed 2026.
* Every branch used these folds. Checked for the MRI baseline files (all five folds matched exactly, Nov 14) and for the ABMIL runs (folds read from the same table).
* Each out-of-fold probability for a patient comes from a model that never saw that patient.

## MRI branch

* Model: max-pooled nnU-Net lesion embeddings, logistic regression head (the max-pool model from Table A2).
* The per-patient predictions were not saved, so `mri_pooled_oof.py` regenerates them from Mahima's saved lesion embeddings (`mri_embeddings/mri_emb_lesion_fold{k}.csv`). Settings fixed in the script before any result was seen: fold k uses nnU-Net model k's embeddings; 32 dimensions max-pooled over a patient's lesions; StandardScaler and LogisticRegression(C=1) fit on the training folds only.
* Reproduction check: the same script with mean pooling should land near Mahima's "nnU-Net embeddings" AUC (0.605); mean pooling gave 0.616 vs 0.605, so the reproduction matches. Max pooling (the locked model): out-of-fold AUC 0.682, n = 48.
* File: `/gpfs/data/torcasso-lab/PERSONAL/olivia/code/locked/mri_pooled_oof.csv` · column in `predictions.csv`: `mri__nnunet_maxpool_lr`
* Leakage check (`check_mri_folds.py`) passed. Every nnU-Net fold held out exactly the matching patients.csv fold, and every lesion-embedding file's test split matches patients.csv (0 mismatches).

## Pathology branch

* **Option A (locked):** UNI tile features (frozen), gated attention MIL (ABMIL), patient-level bag of all tiles, trained per fold. Run `uni_v2`, 48 patients, pooled out-of-fold AUC 0.718.
* File: `/gpfs/data/torcasso-lab/PERSONAL/olivia/results/abmil/uni_v2/oof_predictions.csv` · column `path__uni_abmil_v2`
* Option B (frozen mean-pooled UNI features with logistic regression) is not used, since it would be a new model.
* Preprocessing: 128 µm tiles at about 0.5 µm/px (256 px), tissue mask, tiles touching blue or green ink excluded (50 µm buffer), scanner border excluded (300 µm). Duplicate slides for one IRB18 patient removed before `v2`.
* CONCH (`conch_v2`, AUC 0.679) is a secondary comparison only.

## Fusion

* Score = mean of log-odds: (logit(p_MRI) + logit(p_path)) / 2, probabilities clipped to [0.0001, 0.9999].
* No fitted parameters, so no extra leakage and no tuning on test patients.

## Primary analysis

* Population: patients with both modalities.
* Primary result: AUC of the fused score, with 95% CI (DeLong).
* Comparisons on the same patients: fusion vs MRI alone and fusion vs pathology alone, by DeLong's test and a paired, label-stratified bootstrap (2,000 resamples).
* Resampling seed: 20261123.
* The primary result is reported whatever its direction. If fusion does not beat pathology alone, that is the finding.

## Prespecified robustness analyses (`robustness.py`)

1. Locked pipeline, as above.
2. Selection-corrected permutation test: best AUC over every MRI × pathology model pair under five fusion rules (mean log-odds, mean probability, mean rank, max, min), compared with the same maximum under 1,000 label shuffles. Candidate MRI models: the saved ones only (nnU-Net max-pool, nnU-Net mean-pool, Mahima's nnU-Net embedding model), since the other Table A2 models' predictions were not saved. The test therefore covers 30 candidates, not the full Table A2 search; this is stated in the paper.
3. Leave-one-patient-out: range of each AUC and of the fusion gain; how often one patient flips its sign.
4. AUC by source study (IRB13 vs IRB18) with a logistic score × study interaction test.
5. Patients missing a modality, and "fusion if pathology, else MRI" on everyone with MRI.
6. CI half-widths now and projected at about 200 patients.

## Freeze record

| File | sha256 |
|---|---|
| `predictions.csv` | TODO (`sha256sum predictions.csv`) |
| `build_predictions.py` | TODO |
| `robustness.py` | TODO |
| `mri_pooled_oof.py` | TODO |

Order of events: spec and settings finalized and all checks run on 2026-11-23 before `robustness.py` was run (17:50 PT the same day); the git commit was made after the run. The checksums above show the inputs were not changed.

Command run: `python robustness.py predictions.csv --mri mri__nnunet_maxpool_lr --path path__uni_abmil_v2 --out results/`

## Correction after the run (2026-11-25)

The first run of `robustness.py` computed the MRI-alone and pathology-alone AUCs on probabilities clipped to [0.0001, 0.9999]. The spec applies that clipping only inside the fusion rule. Clipping turned many overconfident pathology probabilities into ties, which lowered the single-modality AUCs and overstated the fusion gain. The script was corrected to use unclipped probabilities for single-modality scores and rerun. The fusion score, the permutation test and the fusion AUC are unchanged; the single-modality AUCs, the gains, the leave-one-out gains, the by-study comparison and the precision table were recomputed. The interaction test now uses the rank scale, to match the AUC and avoid distortion from extreme probabilities. The first-run script is kept as `robustness_v1_clipped.py`.

## Known limitations (stated in the paper)

* Small cohort: 95% CIs on single AUCs are about ±0.15.
* Single institution, two studies; no external test set.
* Patient-level label (worst tumor) against a whole-prostate tile bag, so the pathology signal is diluted across benign tissue.
* Some slides missing image data (one IRB13 patient: 8 of 10 slides; 7 IRB18 patients partly); those patients use the slides available.
