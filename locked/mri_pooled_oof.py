#!/usr/bin/env python
"""
Regenerate out-of-fold predictions for the locked MRI model from Mahima's saved
per-lesion nnU-Net embeddings: pool each patient's lesion embeddings (max, and mean as a
check), then a logistic regression head, trained per fixed fold.

The settings are fixed here, before looking at any result:
  * fold k uses the embeddings from nnU-Net model k (mri_emb_lesion_fold{k}.csv)
  * train on patients.csv fold != k, predict fold == k (usable patients only)
  * features: e0..e31, pooled over a patient's lesions; StandardScaler fit on the training fold
  * LogisticRegression(C=1.0, lbfgs, max_iter=5000), no class weights

Output (long format, for LONG_SOURCES in build_predictions.py):
  mri_pooled_oof.csv with columns case_id, model, fold, prob

Usage: python mri_pooled_oof.py [--out mri_pooled_oof.csv]
Check: the meanpool model should come out close to Mahima's "nnU-Net embeddings" AUC (0.605).
If it does, this pipeline matches hers; if not, ask her which head and pooling Table A2 used.
"""
import argparse
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

PT = "/gpfs/data/torcasso-lab/PERSONAL/olivia/shared/patients.csv"
LESION = "/gpfs/data/torcasso-lab/PERSONAL/mahima/mri_embeddings/mri_emb_lesion_fold{k}.csv"


def key(s):
    m = re.search(r"irb[\s_-]*(13|18)[^0-9]*?0*(\d+)", str(s), re.I)
    return f"{m.group(1)}_{int(m.group(2))}" if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="mri_pooled_oof.csv")
    a = ap.parse_args()

    pt = pd.read_csv(PT).query("usable == 1")
    pt["key"] = [f"{i}_{c}" for i, c in zip(pt.irb, pt.case)]
    fold = dict(zip(pt.key, pt.fold.astype(int)))
    label = dict(zip(pt.key, pt.target_gg3plus.astype(int)))

    rows = []
    for k in range(5):
        df = pd.read_csv(LESION.format(k=k))
        ecols = [c for c in df.columns if re.fullmatch(r"e\d+", c)]
        df["key"] = df["cid"].map(key)
        df = df[df["key"].isin(fold)]
        for pool in ("max", "mean"):
            X = df.groupby("key")[ecols].agg(pool)
            tr = [p for p in X.index if fold[p] != k]
            te = [p for p in X.index if fold[p] == k]
            sc = StandardScaler().fit(X.loc[tr])
            clf = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X.loc[tr]), [label[p] for p in tr])
            prob = clf.predict_proba(sc.transform(X.loc[te]))[:, 1]
            cid = df.drop_duplicates("key").set_index("key")["cid"]
            rows += [{"case_id": cid[p], "model": f"nnunet_{pool}pool_lr", "fold": k, "prob": float(q)}
                     for p, q in zip(te, prob)]
        print(f"fold {k}: {len(ecols)} dims, {df['key'].nunique()} patients, {len(te)} test")

    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    for m, sub in out.groupby("model"):
        y = [label[key(c)] for c in sub.case_id]
        print(f"{m}: n {len(sub)}, out-of-fold AUC {roc_auc_score(y, sub.prob):.3f}")
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
