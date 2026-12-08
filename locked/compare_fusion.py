#!/usr/bin/env python
"""
Compare another fusion model (e.g. Dhanush's contrastive or concatenation model) with the locked
fusion, on the same patients.

Usage (one of):
  python compare_fusion.py --other FILE.csv --id case --prob prob --name contrastive
  python compare_fusion.py --other "DIR/pred_fold{k}.npz" --id cases --prob prob \
         --split-col split --split-value test --name contrastive

Reports: patients covered, whether its folds match patients.csv (if the file has a fold column),
its out-of-fold AUC on the locked 47, and DeLong's test against the locked fusion and each modality.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

from robustness import auc, delong_ci, delong_test, fuse

ME = "/gpfs/data/torcasso-lab/PERSONAL/olivia"


def canon(x):
    s = str(x.decode() if isinstance(x, bytes) else x).strip()
    m = re.search(r"(0756|1681)[\s_-]+0*(\d+)", s)
    if m:
        return f"{13 if m.group(1) == '0756' else 18}_{int(m.group(2))}"
    m = re.search(r"irb[\s_-]*(13|18)[^0-9]*?0*(\d+)", s, re.I)
    return f"{m.group(1)}_{int(m.group(2))}" if m else None


def load(path, a):
    files = [path.format(k=k) for k in range(5)] if "{k}" in path else [path]
    out = []
    for f in files:
        if f.endswith(".npz"):
            d = np.load(f, allow_pickle=True)
            keys = [k for k in (a.id, a.prob, a.split_col, a.fold) if k and k in d.files]
            df = pd.DataFrame({k: np.ravel(d[k]) for k in keys})
            if "{k}" in path and a.fold not in df:
                df["fold"] = int(re.search(r"(\d+)\D*$", os.path.splitext(f)[0]).group(1))
        else:
            df = pd.read_csv(f)
        if a.split_col:
            df = df[df[a.split_col].astype(str) == a.split_value]
        out.append(df)
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--other", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--prob", required=True)
    ap.add_argument("--name", default="other")
    ap.add_argument("--split-col")
    ap.add_argument("--split-value", default="test")
    ap.add_argument("--fold", default="fold")
    ap.add_argument("--pred", default="predictions.csv")
    ap.add_argument("--mri", default="mri__nnunet_maxpool_lr")
    ap.add_argument("--path", default="path__uni_abmil_v2")
    a = ap.parse_args()

    pred = pd.read_csv(a.pred)
    both = pred[pred[a.mri].notna() & pred[a.path].notna()].copy()
    df = load(a.other, a)
    df["key"] = df[a.id].map(canon)
    p = pd.to_numeric(df[a.prob], errors="coerce")
    if not p.dropna().between(0, 1).all():
        print("Values outside [0, 1]: treated as logits")
        p = 1 / (1 + np.exp(-p))
    df["p"] = p
    dup = df.duplicated("key", keep=False)
    if dup.any():
        spread = df[dup].groupby("key")["p"].agg(lambda s: s.max() - s.min())
        if (spread > 1e-6).any():
            print(f"PROBLEM: {int((spread > 1e-6).sum())} patients have several different predictions; "
                  f"the file is not one held-out prediction per patient (check --split-col).")
        df = df.drop_duplicates("key")

    print(f"{a.name}: {len(df)} patients in file")
    if a.fold in df.columns:
        f_pt = dict(zip(pred["key"], pred["fold"]))
        bad = [k for k, f in zip(df["key"], df[a.fold]) if k in f_pt and int(f) != f_pt[k]]
        print(f"  folds vs patients.csv: {'match' if not bad else f'{len(bad)} MISMATCHES, e.g. {bad[:5]}'}")
    else:
        print("  no fold column: cannot check folds (ask which split was used)")

    m = both.merge(df[["key", "p"]], on="key", how="left")
    miss = m.loc[m["p"].isna(), "path_folder"].tolist()
    m = m.dropna(subset=["p"])
    print(f"  overlap with the locked 47: {len(m)} (missing: {miss if miss else 'none'})")
    if len(m) < 10 or m["label"].nunique() < 2:
        print("  too few overlapping patients to compare")
        return
    y = m["label"].values
    so = m["p"].values
    sf = fuse(m[a.mri], m[a.path])
    print(f"\n  On these {len(m)} patients ({int(y.sum())} positive):")
    for lab, s in ((a.name, so), ("locked fusion", sf), ("MRI alone", m[a.mri].values),
                   ("pathology alone", m[a.path].values)):
        v, se, lo, hi = delong_ci(y, s)
        print(f"    {lab:16s} AUC {v:.3f} [{lo:.3f}, {hi:.3f}]")
    for lab, s in (("locked fusion", sf), ("MRI alone", m[a.mri].values), ("pathology alone", m[a.path].values)):
        d, pv = delong_test(y, so, s)
        print(f"    {a.name} minus {lab}: {d:+.3f} (DeLong p = {pv:.3f})")
    print(f"\n  Agreement with locked fusion (Spearman): "
          f"{pd.Series(so).corr(pd.Series(sf), method='spearman'):.2f}")


if __name__ == "__main__":
    main()
