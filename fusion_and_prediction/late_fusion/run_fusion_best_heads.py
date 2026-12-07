"""
Late fusion of the best MRI-only head and the best pathology heads (patient level, GG2 vs GG3+).

Inputs (out-of-fold predictions already produced, same embedding folds):
  prediction_heads/oof_all_heads.csv     pathology heads (encoder, head, fold, case, target, prob)
  mri_patient_heads/oof_mri_heads.csv    MRI heads (cid, y, fold, <model columns>)
Pairs: UNI RandomForest (best pathology head, AUC 0.66), CONCH ABMIL_original (best CONCH head),
       UNI ABMIL_original (reference), each with MRI "max | LR_innerCV" (best MRI head, 0.66).
Fixed fusion rules only (no tuning): mean prob, mean logit, rank average, max, min.
Caveat: both inputs were picked as best-of-many by out-of-fold AUC -> results are optimistic.

Usage: python run_fusion_best_heads.py --root <outputs folder containing the two subfolders>
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

SEED = 2026; EPS = 1e-4; rng = np.random.default_rng(SEED)
MRI_MODEL = "max | LR_innerCV"
PAIRS = [("uni_v1", "RandomForest"), ("conch_v1", "ABMIL_original"), ("uni_v1", "ABMIL_original")]

def to_cid(c):
    return ("Prostate_irb13_" + c.split("-")[-1]) if c.startswith("13-0756-") else ("Prostate_irb18_" + c.split("-")[-1].zfill(3))
def logit(p): p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))
def rank01(x): return (pd.Series(x).rank().values - 1) / (len(x) - 1)

def boot(y, p, n=2000):
    a = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n)) if len(set(y[i])) == 2]
    return np.percentile(a, [2.5, 97.5])
def perm(y, p, n=2000):
    o = roc_auc_score(y, p); return (1 + sum(roc_auc_score(rng.permutation(y), p) >= o for _ in range(n))) / (n + 1)
def paired(y, p1, p2, n=2000):
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    d = np.array(d); return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args(); out = a.out or os.path.join(a.root, "late_fusion_best_heads"); os.makedirs(out, exist_ok=True)
    P = pd.read_csv(os.path.join(a.root, "prediction_heads", "oof_all_heads.csv")); P["cid"] = P.case.map(to_cid)
    M = pd.read_csv(os.path.join(a.root, "mri_patient_heads", "oof_mri_heads.csv"))[["cid", "y", "fold", MRI_MODEL]]
    M = M.rename(columns={MRI_MODEL: "p_mri", "fold": "fold_mri"})
    rows, oofs = [], []
    for enc, head in PAIRS:
        q = P[(P["encoder"] == enc) & (P["head"] == head)][["cid", "fold", "target", "prob"]].rename(columns={"prob": "p_path"})
        d = q.merge(M, on="cid", how="inner")
        assert (d.fold == d.fold_mri).all(), "pathology and MRI folds disagree"
        assert (d.target == d.y).all(), "labels disagree"
        y = d.y.values; pa, pm = d.p_path.values, d.p_mri.values
        cols = {"pathology only": pa, "MRI only": pm,
                "mean prob": (pa + pm) / 2,
                "mean logit": 1 / (1 + np.exp(-(logit(pa) + logit(pm)) / 2)),
                "rank average": (rank01(pa) + rank01(pm)) / 2,
                "max": np.maximum(pa, pm), "min": np.minimum(pa, pm)}
        best_single = "pathology only" if roc_auc_score(y, pa) >= roc_auc_score(y, pm) else "MRI only"
        for name, p in cols.items():
            lo, hi = boot(y, p)
            r = {"pathology": f"{enc} {head}", "mri": MRI_MODEL, "rule": name, "n": len(y), "n_pos": int(y.sum()),
                 "auc": roc_auc_score(y, p), "ci_lo": lo, "ci_hi": hi, "perm_p": perm(y, p),
                 "bal_acc@0.5": balanced_accuracy_score(y, p >= 0.5) if name != "rank average" else np.nan}
            if name not in ("pathology only", "MRI only"):
                m_, l_, h_ = paired(y, p, cols[best_single])
                r.update({"gain_vs_best_single": m_, "gain_lo": l_, "gain_hi": h_, "best_single": best_single})
            rows.append(r)
            oofs.append(pd.DataFrame({"cid": d.cid, "fold": d.fold, "y": y, "pathology": f"{enc} {head}", "rule": name, "p": p}))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(out, "fusion_best_heads_results.csv"), index=False)
    pd.concat(oofs).to_csv(os.path.join(out, "oof_fusion_best_heads.csv"), index=False)
    pd.set_option("display.width", 220); print(R.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
