#!/usr/bin/env python
"""
Leakage check for the MRI branch: do the nnU-Net folds and the lesion-embedding splits
match the fixed folds in patients.csv?

Usage: python check_mri_folds.py
Prints, for each nnU-Net fold, which patients.csv folds its validation (held-out) cases
belong to, then the same for the train/test split stored in each lesion-embedding file.
A clean result is one patients.csv fold per line, equal to the nnU-Net fold number.
"""
import glob
import json
import os
import re

import pandas as pd

PT = "/gpfs/data/torcasso-lab/PERSONAL/olivia/shared/patients.csv"
NNUNET = "/gpfs/data/torcasso-lab/PERSONAL/mahima/nnunet_models"
LESION = "/gpfs/data/torcasso-lab/PERSONAL/mahima/mri_embeddings/mri_emb_lesion_fold{k}.csv"


def key(x):
    s = os.path.basename(str(x))
    m = re.search(r"(0756|1681)[\s_-]+0*(\d+)", s)
    if m:
        return f"{13 if m.group(1) == '0756' else 18}_{int(m.group(2))}"
    m = re.search(r"irb[\s_-]*(13|18)[^0-9]*?0*(\d+)", s, re.I)
    return f"{m.group(1)}_{int(m.group(2))}" if m else None


pt = pd.read_csv(PT)
fold = {f"{i}_{c}": int(f) for i, c, f in zip(pt.irb, pt.case, pt.fold)}


def tally(keys):
    s = pd.Series([fold.get(k, "not in table") for k in keys])
    return dict(sorted(s.value_counts().items(), key=lambda kv: str(kv[0])))


print("== nnU-Net validation cases per fold (from validation/summary.json)")
clean = True
for f in sorted(glob.glob(f"{NNUNET}/*/fold_*/validation/summary.json")):
    k = int(re.search(r"fold_(\d+)", f).group(1))
    d = json.load(open(f))
    cases = sorted({key(r.get("reference_file") or r.get("prediction_file")) for r in d["metric_per_case"]} - {None})
    t = tally(cases)
    ok = set(t) == {k}
    clean &= ok
    print(f"  nnU-Net fold {k}: {len(cases)} cases -> patients.csv folds {t}  {'OK' if ok else 'MISMATCH'}")
print("  nnU-Net folds match patients.csv" if clean else
      "  nnU-Net folds differ from patients.csv: a test patient's embedding may come from a model trained on it")

print("\n== Lesion-embedding files: test split vs patients.csv fold")
for k in range(5):
    p = LESION.format(k=k)
    if not os.path.exists(p):
        print(f"  {p} missing")
        continue
    df = pd.read_csv(p, usecols=lambda c: c in ("fold_model", "cid", "fold", "split"))
    df["key"] = df["cid"].map(key)
    pts = df.drop_duplicates("key")
    test = pts.loc[pts["split"].astype(str) == "test", "key"]
    print(f"  file fold {k}: fold_model {sorted(df['fold_model'].unique().tolist())}, {len(pts)} patients, "
          f"test {len(test)} -> patients.csv folds {tally(test)}; "
          f"file 'fold' column vs patients.csv mismatches: "
          f"{int((pts['fold'] != pts['key'].map(fold).fillna(-1)).sum())}")
