# Late fusion: MRI + pathology scores, GG2 vs GG3+ (patient level)

Combines each patient's out-of-fold MRI probability and pathology probability. All inputs come from the same 5 patient-level folds, and every script checks that folds and labels agree before fusing.

**Owner:** Dhanush Ramachandran

| Script | Round | Pathology | Patients with both | What it does |
| --- | --- | --- | --- | --- |
| `run_late_fusion.py` | First (exploratory) | UNI / CONCH v1 ABMIL | 34–35 | Fixed rules (mean probability, mean log-odds, rank average, max, min) and learned rules fitted leave-one-fold-out (weighted average, logistic stacking, Platt average); thresholds, bootstrap CIs, permutation p. |
| `run_fusion_best_heads.py` | First (exploratory) | Best v1 pathology heads | 34–35 | Same fixed rules for the best MRI head with the best pathology heads. |
| `run_late_fusion_v2.py` | Final | UNI / CONCH v2 ABMIL | 47 | Fixed 50/50 log-odds fusion (main method), rank average, mean probability, and fitted weights (logistic stacking, leave-one-fold-out); bootstrap CI, permutation p vs chance, paired DeLong tests vs the fixed fusion and vs each modality. |

## Inputs

```
<embeddings>/
  mri_patient_heads/oof_mri_heads.csv     out-of-fold MRI probabilities (prediction_heads/mri)
  prediction_heads/oof_all_heads.csv      out-of-fold v1 pathology heads (first round)
  uni_v2/oof_predictions.csv              out-of-fold v2 pathology (final)
  conch_v2/oof_predictions.csv
```

```bash
python run_late_fusion_v2.py --root <embeddings> --out <embeddings>/late_fusion_v2
```

## Final result (`run_late_fusion_v2.py`, UNI v2, 47 patients, 19 GG3+)

| Model | AUC (95% CI) | vs fixed fusion (DeLong p) |
| --- | --- | --- |
| MRI only (max pool + LR) | 0.660 (0.50–0.82) | .19 |
| Pathology only (UNI v2 ABMIL) | 0.705 (0.54–0.85) | .19 |
| **Fixed 50/50 log-odds fusion** | **0.771 (0.62–0.89)**, permutation p = .001 | reference |
| Rank average | 0.758 | .69 |
| Fitted weights (LOFO stacking) | 0.714 | **.018** |

The paper's locked pipeline uses a refit MRI model (logistic regression, C = 1) and reports 0.767; this script uses the saved inner-CV MRI head and matches the paper's "original MRI embeddings" row (0.771). Outputs (`*.csv`) stay on lab storage.
