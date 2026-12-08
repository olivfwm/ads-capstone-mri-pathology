#!/usr/bin/env python
"""
Learned fusion vs the locked fixed fusion, on the same patients (secondary comparison; the locked
result is not changed).

1. Fitted weights: in each outer fold, a logistic regression on the two log-odds
   [logit(MRI), logit(pathology)] is fitted on the other folds' out-of-fold scores and applied to
   the held-out fold. The fitted weights per fold are reported to show their stability.
2. Contrastive alignment: Dhanush's per-patient MRI predictions (one pre-specified head,
   'max | LR_innerCV', his headline model) for the original and each contrastive variant are fused
   with the final pathology predictions using the locked rule (mean of log-odds).

Every model is compared with the locked fusion on the same patients (DeLong).

Usage:
  python learned_fusion.py
  python learned_fusion.py --cl-dir /gpfs/data/torcasso-lab/PERSONAL/dhanush/contrastive_learning/CL_results/evaluation/heads_by_set
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robustness import auc, delong_ci, delong_test, fuse, logit  # noqa: E402
from build_predictions import canon  # noqa: E402

CL_DIR = "/gpfs/data/torcasso-lab/PERSONAL/dhanush/contrastive_learning/CL_results/evaluation/heads_by_set"


def fmt_ci(y, s):
    a, _, lo, hi = delong_ci(y, s)
    return f"{a:.3f} [{lo:.3f}, {hi:.3f}]"


def fitted_weights(df, mri, path):
    """Stacked logistic regression on the two log-odds, fitted on the other folds."""
    X = np.column_stack([logit(df[mri]), logit(df[path])])
    y = df["label"].values
    f = df["fold"].values
    out = np.full(len(df), np.nan)
    rows = []
    for k in sorted(np.unique(f)):
        tr, te = f != k, f == k
        m = LogisticRegression(C=1.0, max_iter=5000).fit(X[tr], y[tr])
        out[te] = m.decision_function(X[te])
        bm, bp = m.coef_[0]
        share = bm / (bm + bp) if (bm + bp) != 0 else np.nan
        rows.append({"fold": int(k), "n_train": int(tr.sum()), "coef_mri": bm, "coef_path": bp,
                     "mri_share": share})
    return out, pd.DataFrame(rows)


def load_cl(cl_dir, head):
    """{set name: DataFrame(key, fold_cl, label_cl, prob)} from Dhanush's oof_mri_heads.csv files."""
    sets = {}
    for p in sorted(glob.glob(os.path.join(cl_dir, "*", "oof_mri_heads.csv"))):
        name = os.path.basename(os.path.dirname(p))
        d = pd.read_csv(p)
        if head not in d.columns:
            print(f"  skip {name}: no column '{head}'")
            continue
        d["key"] = d["cid"].map(canon)
        if d["key"].isna().any():
            raise SystemExit(f"{p}: could not read IDs {d.loc[d['key'].isna(), 'cid'].tolist()}")
        sets[name] = d[["key", "fold", "y", head]].rename(
            columns={"fold": "fold_cl", "y": "label_cl", head: "prob"})
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions.csv")
    ap.add_argument("--mri", default="mri__nnunet_maxpool_lr")
    ap.add_argument("--path", default="path__uni_abmil_v2")
    ap.add_argument("--cl-dir", default=CL_DIR)
    ap.add_argument("--head", default="max | LR_innerCV")
    ap.add_argument("--out", default="results/learned_fusion")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    full = pd.read_csv(a.pred)
    df = full[full[a.mri].notna() & full[a.path].notna()].reset_index(drop=True)
    y = df["label"].values
    locked = fuse(df[a.mri], df[a.path])
    print(f"Patients with both: {len(df)} ({int(y.sum())} positive)\n")

    rows = []

    def add(name, s, note=""):
        d, p = delong_test(y, s, locked)
        rows.append({"model": name, "AUC [95% CI]": fmt_ci(y, s), "minus locked fusion": f"{d:+.3f}",
                     "DeLong p": f"{p:.3f}" if np.isfinite(p) else "", "note": note})
        return s

    add("MRI alone (locked)", df[a.mri].values.astype(float))
    add("Pathology alone (locked)", df[a.path].values.astype(float))
    rows.append({"model": "Fixed fusion (locked)", "AUC [95% CI]": fmt_ci(y, locked),
                 "minus locked fusion": "reference", "DeLong p": "", "note": "mean of log-odds"})

    # 1. fitted weights
    s_fw, wt = fitted_weights(df, a.mri, a.path)
    add("Fitted weights", s_fw, "logistic regression on the two log-odds, fitted on the other folds")
    wt.to_csv(os.path.join(a.out, "fitted_weights_by_fold.csv"), index=False)

    # 2. contrastive alignment
    sets = load_cl(a.cl_dir, a.head)
    checks = []
    for name, d in sets.items():
        m = df.merge(d, on="key", how="left")
        miss = int(m["prob"].isna().sum())
        fold_bad = int((m["fold_cl"].notna() & (m["fold_cl"] != m["fold"])).sum())
        lab_bad = int((m["label_cl"].notna() & (m["label_cl"] != m["label"])).sum())
        checks.append({"set": name, "missing": miss, "fold_mismatch": fold_bad, "label_mismatch": lab_bad})
        if miss or fold_bad or lab_bad:
            print(f"  WARNING {name}: missing {miss}, fold mismatches {fold_bad}, label mismatches {lab_bad}; skipped")
            continue
        p_mri = m["prob"].values.astype(float)
        add(f"{name}: MRI alone", p_mri, f"Dhanush head '{a.head}'")
        add(f"{name}: fixed fusion with final pathology", fuse(p_mri, df[a.path]), "same rule as locked")

    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out, "learned_fusion.csv"), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(a.out, "contrastive_checks.csv"), index=False)

    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    print(t.to_string(index=False))
    print("\nFitted weights by fold (mri_share = MRI coefficient / sum of both):")
    print(wt.round(3).to_string(index=False))
    if checks:
        print("\nContrastive file checks (should be all 0):")
        print(pd.DataFrame(checks).to_string(index=False))
    print(f"\nSaved to {a.out}/")


if __name__ == "__main__":
    main()
