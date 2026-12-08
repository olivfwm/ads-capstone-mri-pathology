#!/usr/bin/env python
"""
Merge existing out-of-fold (OOF) prediction files into one predictions.csv,
one row per patient, one column per model.

Only the CONFIG section needs editing. Then run:
  python build_predictions.py                      # writes predictions.csv next to this script
  python build_predictions.py --out results/predictions.csv

What it handles:
  * file types: csv, tsv, parquet, npz, npy (structured, or plain with a separate ID file), pkl, json
  * per-fold files: put {k} in the path, e.g. pred_fold{k}.npz (k = 0..4)
  * keep only the held-out rows of per-fold files: split_col / split_value
  * logits instead of probabilities: scale = 'auto' (default), 'prob' or 'logit'
  * different patient ID formats, all mapped to one key "<irb>_<case>":
      13-0756-001, Hybrid_R01_18-1681-01, Hybrid-R01_18-1681-01, Hybrid R01_18-1681-01,
      irb13_pat001, irb18_pat001, Prostate_irb13_001, irb13_pat001_cons_pt.mat, 13_001
  * cross-checks: fold and label columns in a source are compared with the patient table

Every model column name must start with "mri__" or "path__".
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

# =============================================================================
# CONFIG (edit this section only)
# =============================================================================
ME = "/gpfs/data/torcasso-lab/PERSONAL/olivia"
MAHIMA = "/gpfs/data/torcasso-lab/PERSONAL/mahima"

PATIENT_TABLE = f"{ME}/shared/patients.csv"
PT_IRB_COL = "irb"                  # 13 or 18
PT_CASE_COL = "case"                # case number
PT_FOLD_COL = "fold"                # 0..4 (fixed folds, seed 2026, stratified by grade)
PT_LABEL_COL = "target_gg3plus"     # 1 = worst tumor grade group 3+, 0 = grade group 2
PT_STUDY_COL = "irb"                # source study for the by-study analysis
PT_ROW_FILTER = "usable == 1"       # pandas query string, or None for all rows

# One entry per model. Required: col, path, id, prob.
# Optional: split_col + split_value (keep held-out rows only), fold (source fold column to
# cross-check), label (source label column to cross-check), scale ('auto' | 'prob' | 'logit'),
# ids_path (for a plain .npy of scores: a file with the matching IDs), npz_key_len (ignored).
SOURCES = [
    # Pathology: patient-level ABMIL out-of-fold probabilities (Option A in LOCKED_PIPELINE.md)
    dict(col="path__uni_abmil_v2", path=f"{ME}/results/abmil/uni_v2/oof_predictions.csv",
         id="case", prob="prob", fold="fold", label="target"),
    dict(col="path__conch_abmil_v2", path=f"{ME}/results/abmil/conch_v2/oof_predictions.csv",
         id="case", prob="prob", fold="fold", label="target"),

    # MRI: Mahima's "nnU-Net embeddings" model (mri_baseline_results.csv, AUC 0.605). Held-out rows only.
    dict(col="mri__nnunet_emb_mahima", path=f"{MAHIMA}/mri_predictions/pred_fold{{k}}.npz",
         id="cases", prob="prob", label="label", split_col="split", split_value="test"),

]

# Long-format files: one row per (patient, model). Each model becomes a column
# named prefix + model name. Use this for the full set of Table A2 MRI models.
LONG_SOURCES = [
    # MRI: the locked model, max-pooled nnU-Net lesion embeddings + logistic regression, regenerated
    # from Mahima's lesion embeddings by mri_pooled_oof.py. Gives mri__nnunet_maxpool_lr (locked)
    # and mri__nnunet_meanpool_lr (check against mri__nnunet_emb_mahima).
    dict(prefix="mri__", path=f"{ME}/code/locked/mri_pooled_oof.csv", id="case_id", model="model",
         prob="prob", fold="fold"),
    # More Table A2 models, if Mahima exports them in the same long format:
    # dict(prefix="mri__", path="TODO/table_a2_oof.csv", id="case_id", model="model", prob="prob"),
]
# =============================================================================


def canon(x):
    """Map any known patient ID format to '<irb>_<case>' (e.g. '13_001', '18_3'), or None."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    if isinstance(x, bytes):
        x = x.decode()
    s = str(x).strip()
    m = re.search(r"(0756|1681)[\s_-]+0*(\d+)", s)
    if m:
        return f"{13 if m.group(1) == '0756' else 18}_{int(m.group(2))}"
    m = re.search(r"irb[\s_-]*(13|18)[^0-9]*?0*(\d+)", s, re.I)
    if m:
        return f"{m.group(1)}_{int(m.group(2))}"
    m = re.fullmatch(r"(13|18)[\s_-]+0*(\d+)", s)
    if m:
        return f"{m.group(1)}_{int(m.group(2))}"
    return None


def load_table(path, src):
    """Read one file into a DataFrame."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".tsv"):
        return pd.read_csv(path, sep="\t" if ext == ".tsv" else ",")
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext == ".json":
        return pd.read_json(path)
    if ext in (".pkl", ".pickle"):
        obj = pd.read_pickle(path)
        if isinstance(obj, pd.DataFrame):
            return obj
        if isinstance(obj, dict):
            return pd.DataFrame({k: np.ravel(v) for k, v in obj.items()
                                 if np.ndim(v) <= 1 or np.shape(v)[-1] == 1})
        raise ValueError(f"{path}: pickle holds {type(obj).__name__}, expected DataFrame or dict")
    if ext == ".npz":
        d = np.load(path, allow_pickle=True)
        need = [src["id"], src["prob"]] + [src[k] for k in ("split_col", "fold", "label") if src.get(k)]
        missing = [k for k in need if k not in d.files]
        if missing:
            raise KeyError(f"{path}: keys {missing} not found; keys are {d.files}")
        return pd.DataFrame({k: np.ravel(d[k]) for k in need})
    if ext == ".npy":
        a = np.load(path, allow_pickle=True)
        if a.dtype.names:
            return pd.DataFrame(a)
        if not src.get("ids_path"):
            raise ValueError(f"{path}: plain array without IDs; set ids_path for this source")
        ids = np.load(src["ids_path"], allow_pickle=True)
        return pd.DataFrame({src["id"]: np.ravel(ids), src["prob"]: np.ravel(a)})
    raise ValueError(f"{path}: unsupported file type")


def expand(path):
    """Paths with {k} become the five per-fold files."""
    if "{k}" in path:
        return [path.format(k=k) for k in range(5)]
    hits = sorted(glob.glob(path))
    return hits or [path]


def to_prob(v, scale, name):
    v = pd.to_numeric(v, errors="coerce").astype(float)
    if scale == "auto":
        scale = "prob" if v.dropna().between(0, 1).all() else "logit"
        print(f"    {name}: values read as {scale}s")
    if scale == "logit":
        v = 1 / (1 + np.exp(-v))
    return v


def read_source(src):
    frames = []
    for p in expand(src["path"]):
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        df = load_table(p, src)
        if src.get("split_col"):
            df = df[df[src["split_col"]].astype(str) == str(src["split_value"])]
        df = df.copy()
        df["__file"] = os.path.basename(p)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for k in ("id", "prob"):
        if src[k] not in df.columns:
            raise KeyError(f"{src['path']}: column '{src[k]}' not found; columns are {list(df.columns)}")
    df["key"] = df[src["id"]].map(canon)
    bad = df.loc[df["key"].isna(), src["id"]].astype(str).unique()
    if len(bad):
        print(f"    WARNING: {len(bad)} IDs not recognised, e.g. {list(bad[:3])}")
    df = df.dropna(subset=["key"])
    df["p"] = to_prob(df[src["prob"]], src.get("scale", "auto"), src.get("col", src.get("prefix")))
    return df


def dedupe(df, name):
    dup = df[df.duplicated("key", keep=False)]
    if dup.empty:
        return df
    spread = dup.groupby("key")["p"].agg(lambda s: s.max() - s.min())
    if (spread > 1e-6).any():
        raise ValueError(f"{name}: patients with different predictions in several rows: "
                         f"{list(spread[spread > 1e-6].index[:5])}. A patient appears in more than "
                         f"one held-out set; check split_col / split_value.")
    print(f"    {name}: {dup['key'].nunique()} patients repeated with identical values, kept once")
    return df.drop_duplicates("key")


def rank_auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().values
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "predictions.csv"))
    a = ap.parse_args()

    pt = pd.read_csv(PATIENT_TABLE)
    if PT_ROW_FILTER:
        pt = pt.query(PT_ROW_FILTER)
    pt = pt.copy()
    pt["key"] = [f"{int(i)}_{int(c)}" for i, c in zip(pt[PT_IRB_COL], pt[PT_CASE_COL])]
    if pt["key"].duplicated().any():
        sys.exit(f"Patient table has duplicate patients: {pt.loc[pt['key'].duplicated(), 'key'].tolist()}")
    out = pd.DataFrame({
        "key": pt["key"].values,
        "path_folder": pt["path_folder"].values if "path_folder" in pt else pt["key"].values,
        "fold": pt[PT_FOLD_COL].astype(int).values,
        "label": pt[PT_LABEL_COL].astype(int).values,
        "study": pt[PT_STUDY_COL].values,
    })
    print(f"Patient table: {len(out)} patients, {int(out['label'].sum())} positive "
          f"({PT_LABEL_COL}), folds {sorted(out['fold'].unique().tolist())}")
    keys = set(out["key"])
    fold_of = dict(zip(out["key"], out["fold"]))
    label_of = dict(zip(out["key"], out["label"]))
    problems = 0

    def attach(col, df, src):
        nonlocal problems
        if not col.startswith(("mri__", "path__")):
            sys.exit(f"Column name '{col}' must start with mri__ or path__")
        if col in out.columns:
            sys.exit(f"Column '{col}' defined twice")
        df = dedupe(df, col)
        extra = sorted(set(df["key"]) - keys)
        if extra:
            print(f"    {col}: {len(extra)} patients not in the table (ignored), e.g. {extra[:3]}")
        df = df[df["key"].isin(keys)]
        for chk, ref, what in (("fold", fold_of, "fold"), ("label", label_of, "label")):
            c = src.get(chk)
            if c and c in df.columns:
                mism = [k for k, v in zip(df["key"], df[c]) if pd.notna(v) and int(v) != ref[k]]
                if mism:
                    problems += 1
                    print(f"    PROBLEM {col}: {len(mism)} patients with a different {what} than the "
                          f"patient table, e.g. {mism[:5]}")
        out[col] = out["key"].map(dict(zip(df["key"], df["p"])))

    for src in SOURCES:
        print(f"\n{src['col']}  <-  {src['path']}")
        attach(src["col"], read_source(src), src)

    for src in LONG_SOURCES:
        print(f"\n{src['prefix']}*  <-  {src['path']}")
        df = read_source(src)
        if src["model"] not in df.columns:
            sys.exit(f"{src['path']}: model column '{src['model']}' not found")
        for model, sub in df.groupby(src["model"]):
            name = src["prefix"] + re.sub(r"[^A-Za-z0-9]+", "_", str(model)).strip("_")
            attach(name, sub, src)

    model_cols = [c for c in out.columns if c.startswith(("mri__", "path__"))]
    mri_cols = [c for c in model_cols if c.startswith("mri__")]
    path_cols = [c for c in model_cols if c.startswith("path__")]

    print("\n" + "=" * 78)
    print(f"{'column':40s} {'n':>4s} {'pos':>4s} {'AUC':>6s}  missing patients")
    for c in model_cols:
        have = out[c].notna()
        miss = out.loc[~have, "path_folder"].tolist()
        auc = rank_auc(out.loc[have, "label"], out.loc[have, c])
        tail = ", ".join(map(str, miss[:4])) + (f" (+{len(miss) - 4})" if len(miss) > 4 else "")
        print(f"{c[:40]:40s} {have.sum():4d} {int(out.loc[have, 'label'].sum()):4d} {auc:6.3f}  {tail}")
    any_mri = out[mri_cols].notna().any(axis=1) if mri_cols else pd.Series(False, index=out.index)
    any_path = out[path_cols].notna().any(axis=1) if path_cols else pd.Series(False, index=out.index)
    print(f"\nPatients: {len(out)} in table | any MRI {any_mri.sum()} | any pathology {any_path.sum()} "
          f"| both {(any_mri & any_path).sum()}")
    print(f"MRI models: {len(mri_cols)} | pathology models: {len(path_cols)}")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"\nWrote {a.out}")
    if problems:
        print(f"\n{problems} cross-check problem(s) above: resolve them before running robustness.py.")
        sys.exit(1)


if __name__ == "__main__":
    main()
