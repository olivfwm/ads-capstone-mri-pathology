# MRI-only prediction heads, patient level: GG2 vs. GG3+

**Owner:** Dhanush Ramachandran. First round (exploratory): results below use the v1 pathology embeddings and the patients available at the time; the final evaluation is in `late_fusion/` (`run_late_fusion_v2.py`).

## Setup
- **Target:** `target_gg3plus` from `patients.csv` (usable patients only).
  - 48 patients have MRI; 20 of them are GG3+.
  - Patient 119 has no MRI.
- **Folds:** read from the `split` column of each `mri_emb_lesion_fold{k}.csv`.
  - Heads for fold k are fit on that fold-model's train patients and scored on its test patients.
- **Inputs:** 32-d nnU-Net lesion embeddings, 110 lesions in total. Each patient's lesions are pooled four ways: mean, max, volume-weighted mean, or largest lesion.
  - Each pool is run with and without log total volume + lesion count.
  - Plus a volume + count-only baseline.
- **Heads:**
  - LR with inner-CV C
  - LR C = 0.01
  - PCA8 + LR
  - shrinkage LDA
  - linear SVM
  - cosine kNN5
  - RF (depth 3)
- **Lesion-MIL:** LR fit on individual lesions, each labelled with its patient's label. The patient score is the max or the mean of the lesion probabilities.
- **Totals:** 66 models.
- **Primary model, fixed before running:** mean pool + volume/count + LR inner-CV.
- **Statistics:** AUC with bootstrap 95% CI (2,000 resamples), one-sided permutation p (2,000), balanced accuracy at 0.5, and Brier score vs. a constant prediction (0.243).

## Results (pooled out-of-fold, n = 48)

| Model | AUC (95% CI) | Perm p | Brier | Train AUC |
|---|---|---|---|---|
| **Primary: mean + vol, LR inner-CV** | 0.55 (0.37–0.71) | 0.30 | 0.32 | 0.78 |
| Best: max pool, LR inner-CV | 0.66 (0.51–0.81) | 0.03 | 0.26 | 0.79 |
| mean pool, linear SVM | 0.65 (0.49–0.81) | 0.04 | — | 0.66 |
| max pool, LDA shrinkage | 0.64 (0.47–0.80) | 0.05 | 0.26 | 0.70 |
| mean pool, LDA shrinkage | 0.63 (0.46–0.79) | 0.06 | 0.27 | 0.73 |
| Volume + count only (best head) | 0.61 (0.44–0.76) | 0.10 | 0.25 | 0.76 |
| Lesion-MIL (best) | 0.50 | 0.51 | 0.30 | 0.73 |
| Random forest (all feature sets) | 0.39–0.54 | — | — | **0.98–0.99** |

The median AUC across all 66 models is about 0.54.

Full tables: `mri_heads_summary.csv`, `mri_heads_by_fold.csv`, `oof_mri_heads.csv`.

## Verdict
1. **MRI embeddings alone do not reliably separate GG2 from GG3+.**
   - The pre-specified primary model scores AUC 0.55, which is chance level.
   - No model's Brier score beats the constant-prediction baseline of 0.243.
2. **The best AUC (0.66, p = 0.03) is within what the search alone would produce.**
   - It is the top of 66 models.
   - The earlier random-label smoke test, with fewer models, already reached AUC 0.64 with p = 0.01.
   - After correcting for multiple comparisons, nothing is significant.
3. **Consistent pattern: max pooling beats largest-lesion pooling, and adding volume/count tends to hurt.**
   - The pooled signal, if any, comes from the most extreme lesion per embedding dimension, not from tumor size.
   - The volume-only baseline is unstable: 0.37–0.61 depending on the head.
4. **Lesion-MIL does worse.** Giving every lesion its patient's label adds noise, because GG3+ patients also have GG2 lesions.
5. **The random forests overfit badly:** train AUC 0.99, held-out AUC at or below 0.54.

## Implications
- For late fusion, "max pool + LR inner-CV" is the MRI branch to pre-register. It matches the earlier late-fusion run's best MRI choice, but it must be confirmed with repeated CV or new patients.
- The MRI encoder was trained for segmentation (nnU-Net), not grading. That likely explains the weak signal.
- Things that would most likely help:
  - HM-MRI tissue-composition maps (epithelium/lumen fractions per lesion);
  - ADC statistics per lesion;
  - an encoder fine-tuned for grade.
