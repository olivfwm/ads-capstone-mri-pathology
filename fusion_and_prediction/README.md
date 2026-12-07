# Fusion and prediction: Dhanush Ramachandran's analysis code

Patient-level prediction of GG2 vs GG3+ from MRI and whole-slide pathology, all on the same 5 patient-level folds.

| Folder | Contents |
| --- | --- |
| `prediction_heads/` | Out-of-fold heads on frozen embeddings: `mri/` (66 patient-level models, lesion-level heads) and `pathology/` (ABMIL slide embeddings, pooled raw tile features) |
| `late_fusion/` | Fusion of the MRI and pathology scores: first round (v1 pathology, 34–35 patients) and the final v2 evaluation on 47 patients (`run_late_fusion_v2.py`) |
| `contrastive/` | Contrastive fine-tuning of the MRI nnU-Net, label-free pathology targets, tile pooling, Optuna search, evaluation, Slurm job scripts (`slurm/`) |
| `paper_figures/` | Findings and architecture figures for the final paper |

Order of use: `prediction_heads/` produces the out-of-fold probabilities that `late_fusion/` combines; `contrastive/` produces alternative MRI embeddings that are evaluated with the same heads and fusion; `paper_figures/` plots the results. Every script takes the data folder (`--root <embeddings>`) as an argument; outputs and data are not stored here. Each folder has its own README.
