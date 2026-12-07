# Prediction heads (patient level, GG2 vs GG3+)

**Owner:** Dhanush Ramachandran

Simple classifiers on frozen embeddings, fit per fold on that fold's training patients and scored on its test patients, so every prediction is out-of-fold. These out-of-fold probabilities are the inputs to `late_fusion/`.

| Folder | Scripts |
| --- | --- |
| `pathology/` | `run_heads.py`: 8 heads on the fold-wise ABMIL slide embeddings (UNI, CONCH); `run_heads_on_raw_features.py`: heads on pooled raw tile features |
| `mri/` | `run_mri_patient_heads.py`: 66 MRI models (4 lesion poolings, with and without volume, 7 heads); `run_mri_lesion_heads.py`: lesion-level heads (needs lesion grade labels) |

```bash
python pathology/run_heads.py --root <embeddings>
python mri/run_mri_patient_heads.py --root <embeddings>
```
