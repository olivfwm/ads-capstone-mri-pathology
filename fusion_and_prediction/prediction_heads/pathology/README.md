# Prediction-head experiments on UNI / CONCH ABMIL embeddings

**Owner:** Dhanush Ramachandran. First round (exploratory): results below use the v1 pathology embeddings and the patients available at the time; the final evaluation is in `late_fusion/` (`run_late_fusion_v2.py`).

## Setup
- **Inputs:** `uni_v1/emb_fold{k}.npz` and `conch_v1/emb_fold{k}.npz`. Each holds a 512-d ABMIL slide embedding per patient, made by fold k's trained ABMIL, with a train/test split column.
- **Leakage rule:** for fold k, each head is fit on fold-k *train* rows and scored on fold-k *test* rows. Out-of-fold predictions are pooled over the 5 folds (UNI n = 36, 16 positive; CONCH n = 35, 15 positive).
- **Heads tried:**
  - L2 logistic regression (C tuned by inner 3-fold CV)
  - L2 logistic regression (C = 0.01)
  - PCA(8) + logistic regression
  - shrinkage LDA
  - linear SVM
  - cosine kNN (k = 5)
  - shallow random forest
  - UNI + CONCH fusion: averaged ABMIL probabilities, and concatenated embeddings with logistic regression
- **Statistics:** AUC with patient bootstrap 95% CI (2,000 resamples), one-sided permutation p-value (2,000 permutations), balanced accuracy and macro F1 at 0.5, Brier score vs. a constant prediction.

## Key diagnostic
In every fold, the original ABMIL reaches **AUC 0.98–1.0 on its own training patients** but about 0.5–0.6 on held-out patients. That is strong overfitting. Heads fitted on these training embeddings inherit it, because the training embeddings are already perfectly separated.

## Results (pooled out-of-fold)

| Encoder | Best head | AUC (95% CI) | Perm p | Bal. acc | Brier (constant guess) |
|---|---|---|---|---|---|
| UNI | Random forest | 0.66 (0.48–0.83) | 0.07 | 0.55 | 0.34 (0.25) |
| UNI | ABMIL original | 0.64 (0.44–0.83) | 0.08 | 0.60 | 0.37 (0.25) |
| UNI | LR, inner-CV C | 0.61 (0.41–0.79) | 0.13 | 0.62 | **0.24** (0.25) |
| CONCH | ABMIL original | 0.62 (0.42–0.80) | 0.12 | 0.61 | 0.30 (0.25) |
| CONCH | Random forest | 0.61 (0.40–0.80) | 0.14 | 0.56 | 0.34 (0.25) |
| UNI + CONCH | Averaged ABMIL probabilities | 0.62 (0.42–0.80) | 0.11 | 0.56 | 0.31 (0.25) |

Full tables: `results_summary.csv` (all heads), `results_by_fold.csv`, `oof_all_heads.csv`.

## Verdict
- **No head is reliably better than chance.**
  - Every AUC falls between 0.58 and 0.66.
  - Every 95% CI includes 0.5.
  - No permutation p-value is below 0.05.
  - The differences between heads are within noise, and comparing 20 heads inflates the best score.
- **A new head can't fix this.** The limit is the overfit embeddings plus the small cohort (about 36 patients, 7 per test fold).
- **The well-regularized logistic regression is the most honest model.** It is the only one whose Brier score matches a constant guess, and it shrinks toward predicting the prevalence. In other words, the embeddings carry little transferable signal.
- **UNI vs. CONCH:** similar. UNI is marginally higher, not significantly so.
- **Fusing the two encoders adds nothing.**

## Recommended next steps
1. **Run `run_heads_on_raw_features.py` on the cluster.** It mean- and std-pools the *frozen* UNI/CONCH tile features per patient, with no ABMIL training involved, and fits simple heads with repeated CV. This removes the overfit-embedding problem.
2. If ABMIL is kept:
   - use far fewer parameters (hidden size 64–128 instead of 512);
   - raise dropout to 0.5 or more and weight decay to about 1e-2;
   - stop early on an inner validation split instead of a fixed 30 epochs.
3. Check the label definition and the cohort size. 36 patients with 44% positive differs from the paper's 53 patients and about 70% GG2+ lesions.
4. Repeat CV with several seeds before reporting any single number.
