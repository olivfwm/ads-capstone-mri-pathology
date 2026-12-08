# Contrastive shared space on frozen embeddings

Patients: 47 (19 grade group 3+). Seeds 5, base 20261202.

## H1 Alignment (held-out retrieval)

* Contrastive: mean percentile rank of the true match 0.550 (chance 0.5), permutation p = 0.1254
* CCA: 0.485, p = 0.6202

```
 fold  n_train  n_test  final_loss_mean  chance_loss  train_pct_rank  test_pct_rank  test_top1  cca_test_pct_rank
    0       38       9            0.859        3.638           1.000          0.403      0.111              0.569
    1       37      10            0.978        3.611           1.000          0.622      0.100              0.300
    2       37      10            1.607        3.611           0.988          0.600      0.000              0.467
    3       38       9            1.540        3.638           0.989          0.514      0.000              0.653
    4       38       9            1.130        3.638           0.997          0.597      0.111              0.458
```

## Prediction (AUC, held out)

| Model | AUC [95% CI] | vs locked fusion | p | vs raw counterpart | p |
|---|---|---|---|---|---|
| Locked MRI alone | 0.680 [0.524, 0.837] | -0.086 | 0.319 |  |  |
| Locked pathology alone (ABMIL) | 0.705 [0.549, 0.861] | -0.062 | 0.174 |  |  |
| Locked fusion | 0.767 [0.624, 0.910] | +0.000 | nan |  |  |
| Raw MRI, same features | 0.679 [0.522, 0.835] | -0.088 | 0.315 |  |  |
| Raw mean UNI pathology | 0.541 [0.362, 0.720] | -0.226 | 0.010 |  |  |
| Raw fusion (mean log-odds) | 0.635 [0.467, 0.803] | -0.132 | 0.042 |  |  |
| Contrastive: MRI from shared space (H2) | 0.637 [0.473, 0.801] | -0.130 | 0.230 | -0.041 | 0.666 |
| Contrastive: pathology from shared space | 0.380 [0.208, 0.551] | -0.387 | 0.000 | -0.162 | 0.104 |
| Contrastive: fusion in shared space (H3) | 0.560 [0.386, 0.735] | -0.207 | 0.032 | -0.075 | 0.458 |
| Contrastive: cross-modal, path probe on MRI (exploratory) | 0.573 [0.402, 0.744] | -0.194 | 0.082 | -0.105 | 0.291 |
| CCA: MRI | 0.489 [0.318, 0.659] | -0.278 | 0.002 | -0.190 | 0.061 |
| CCA: fusion | 0.453 [0.283, 0.623] | -0.314 | 0.001 | -0.182 | 0.087 |

Raw counterpart: the same inputs without the shared space (cross-modal is compared with raw MRI). Secondary analysis; the locked result is unchanged.
Read H1 first: only held-out retrieval shows real alignment. Training pairs are easy to memorize, so a low training loss and even the cross-modal probe can look good without it.
