# Robustness report

MRI: `mri__nnunet_maxpool_lr` | Pathology: `path__uni_abmil_v2` | seed 20261123

Single-modality AUCs use the unclipped probabilities; clipping to [1e-4, 1 - 1e-4] applies only inside the fusion rule.

## 1. Locked pipeline (n = 47, 19 positive)

| Score | AUC [95% CI, DeLong] |
|---|---|
| MRI | 0.680 [0.524, 0.837] |
| Pathology | 0.705 [0.549, 0.861] |
| Fusion | 0.767 [0.624, 0.910] |

| Comparison | Difference | Bootstrap 95% CI | DeLong p | Bootstrap p |
|---|---|---|---|---|
| Fusion minus MRI | 0.086 | [-0.083, 0.263] | 0.319 | 0.332 |
| Fusion minus pathology | 0.062 | [-0.032, 0.147] | 0.174 | 0.179 |

## 2. Selection-corrected permutation test

30 candidates (3 MRI x 2 pathology models x 5 rules), 1000 shuffles.

* Locked fusion AUC 0.767, rank 1 of 30.
* Best candidate AUC 0.767 (mri__nnunet_maxpool_lr + path__uni_abmil_v2, mean_logodds).
* 95th percentile of the best AUC under shuffled labels: 0.705.
* p (locked, uncorrected) = 0.001; p (locked, against the best-of-all null) = 0.005; p (best candidate, corrected) = 0.005.

## 3. Leave-one-patient-out

| | Full | Min | Max |
|---|---|---|---|
| mri | 0.680 | 0.663 | 0.706 |
| pathology | 0.705 | 0.688 | 0.742 |
| fusion | 0.767 | 0.754 | 0.798 |
| gain_vs_mri | 0.086 | 0.056 | 0.115 |
| gain_vs_path | 0.062 | 0.045 | 0.087 |

Removing one patient flips the sign of the gain over MRI in 0 case(s) and over pathology in 0 case(s).

## 4. By source study

| Score | Study | n | Positive | AUC [95% CI] |
|---|---|---|---|---|
| mri | 13 | 18 | 7 | 0.831 [0.638, 1.000] |
| mri | 18 | 29 | 12 | 0.588 [0.371, 0.805] |
| pathology | 13 | 18 | 7 | 0.714 [0.440, 0.989] |
| pathology | 18 | 29 | 12 | 0.686 [0.481, 0.892] |
| fusion | 13 | 18 | 7 | 0.844 [0.628, 1.000] |
| fusion | 18 | 29 | 12 | 0.740 [0.551, 0.930] |

Interaction (score x study), mri: LR 2.61, p = 0.106 

Interaction (score x study), pathology: LR 0.11, p = 0.745 

Interaction (score x study), fusion: LR 0.90, p = 0.344 

## 5. Patients missing a modality

MRI 48 | pathology 48 | both 47.
Missing pathology: One case
Missing MRI: One case
MRI AUC on all MRI patients 0.682 vs on patients with both 0.680.
Fusion if pathology, else MRI (n = 48): AUC 0.771 [0.632, 0.911], minus MRI 0.089, DeLong p = 0.294.

## 6. Precision now vs n = 200

| | 95% CI half-width now | At target n |
|---|---|---|
| mri | ±0.156 | ±0.076 |
| pathology | ±0.156 | ±0.076 |
| fusion | ±0.143 | ±0.069 |
| fusion_minus_mri | ±0.173 | ±0.084 |
| fusion_minus_pathology | ±0.089 | ±0.043 |

Assumption: same prevalence and case mix; half-width scales with 1/sqrt(n).
