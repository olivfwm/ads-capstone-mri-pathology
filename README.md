# Multimodal MRI-Pathology Framework for Precision Prostate Cancer Detection

Capstone project for the MS in Applied Data Science, University of Chicago, in collaboration with the UChicago Departments of Radiology and Pathology.

**Team:** Dhanush Ramachandran, Olivia Fang, Mahima Goyal
**Supervisor:** Utku Pamuksuz

## Question

Does combining prostate MRI with whole-mount pathology identify aggressive prostate cancer better than either one alone? Each patient is classified as grade group 2 (Gleason 3+4) or grade group 3 and above (4+3 or worse), the split that separates surveillance from treatment.

## Result

Final evaluation of a pipeline fixed in writing before it was run, on the 47 patients with both modalities (19 with grade group 3 or above), out-of-fold over 5 shared patient folds:

| Model | AUC (95% CI) |
| --- | --- |
| MRI alone (nnU-Net lesion embeddings, max-pooled, logistic regression) | 0.68 (0.52 to 0.84) |
| Pathology alone (UNI tile features, gated ABMIL) | 0.70 (0.55 to 0.86) |
| Fusion (mean of the two models' log-odds, no fitted weights) | 0.77 (0.62 to 0.91) |

* Picking the best of 30 candidate pipelines reached 0.77 or higher on shuffled labels in only 4 of 1,000 shuffles (selection-corrected p = .005).
* Leaving out any one patient kept fusion between 0.75 and 0.80; fusion was highest in both source studies.
* The gain over each modality is consistent but not yet statistically significant on 47 patients.
* The two modalities were nearly uncorrelated (Spearman 0.06): 11 of the 19 aggressive cases were flagged by only one of them.
* Learned fusion (fitted weights, two contrastive designs) did not beat the fixed rule at this sample size.

Full details are in the capstone paper.

## Repository structure

| Folder | Contents | Owner |
| --- | --- | --- |
| `pathology/` | Notebooks 01 to 04: slide exploration, ink regions and outline closing, tile labeling, UNI vs CONCH comparison | Olivia Fang |
| `pathology/scripts/` | `extract_features.py` (tissue and ink masks, tiling, UNI/CONCH tile embeddings), `run_extract.sbatch`, `train_abmil.py` (patient-level gated ABMIL), `gleason_distribution.py`, `pipeline_diagram.py` | Olivia Fang |
| `cohort/` | `build_labels.py`: patient table with the grade target and the 5 shared folds | Olivia Fang |
| `mri/` | nnU-Net training on shared folds, lesion and patient MRI embeddings, MRI-only predictions | Mahima Goyal |
| `fusion_and_prediction/` | Prediction heads, first-round and v2 late fusion, contrastive MRI fine-tuning, paper figures | Dhanush Ramachandran |
| `fusion/` | Early concatenation baseline (exploratory) | Olivia Fang |
| `locked/` | The final pre-specified pipeline: spec, scripts, robustness checks, learned fusion and shared-space comparisons, summary results | Olivia Fang |

Each folder has its own README.

### `locked/`

| File | Purpose |
| --- | --- |
| `LOCKED_PIPELINE.md` | Written specification fixed before the final run, with input checksums |
| `build_predictions.py` | Merges the stored out-of-fold MRI and pathology predictions into one patient table |
| `mri_pooled_oof.py`, `check_mri_folds.py` | MRI max-pooled head and fold agreement check |
| `robustness.py` | Main result, DeLong tests, selection-corrected permutation test, leave-one-patient-out, by-study results |
| `compare_fusion.py` | Other fusion rules against the locked one |
| `learned_fusion.py` | Fusion with fitted weights and the contrastive MRI embeddings, on the same patients and folds |
| `shared_space.py` | Pre-specified contrastive shared-space test on frozen embeddings |
| `slide_figures.py` | Presentation figures |
| `archive/robustness_v1_clipped.py` | First version of `robustness.py`, kept for the record (a probability-clipping step was corrected before the final report) |
| `results/` | Summary outputs only (no per-patient rows) |

## Data

**No patient data is stored in this repository.** Slides, MRI, spreadsheets, features, model weights and per-patient predictions stay on lab storage under the studies' institutional review board protocols. Scripts take data locations as arguments or constants at the top of each file; paths point to the lab cluster.

## Setup

```bash
conda env create -f environment.yml
```

Two packages need their own source:

* PyTorch builds for CUDA 12.8: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
* CONCH: `pip install git+https://github.com/Mahmoodlab/CONCH.git` (the `conch` package on PyPI is a different project)

UNI and CONCH weights are gated on Hugging Face; request access and log in with `huggingface-cli login`. The MRI branch has its own `mri/requirements.txt`.
