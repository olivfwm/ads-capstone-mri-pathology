# Paper figures (Findings section)

**Owner:** Dhanush Ramachandran

| Script | Output |
| --- | --- |
| `make_figures.py` | Findings figures: pathology heads, MRI models, fusion bars, forest plot, complementarity, decision, by-study. Reads the result CSVs written by `prediction_heads/` and `late_fusion/`. |
| `make_architecture.py` | Architecture figure of the implemented pipeline. |

```bash
python make_figures.py <embeddings folder with result subfolders> <output folder>
python make_architecture.py <output folder>
```

Figures are written outside the repository (they are derived from patient-level results).
