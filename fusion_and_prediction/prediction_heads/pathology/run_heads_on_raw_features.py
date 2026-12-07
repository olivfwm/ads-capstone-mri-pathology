"""
Prediction heads on RAW foundation-model tile features (run on the cluster).

Why: the ABMIL slide embeddings in emb_fold*.npz come from ABMILs that reached
AUC 1.0 on their own training patients, so heads fitted on those training
embeddings inherit the overfit. Pooling the frozen UNI/CONCH tile features per
patient (mean + std) gives slide vectors that no model has seen labels for,
so simple heads can be tuned and tested without that bias.

Expected inputs (edit the two paths below or pass flags):
  --features  folder with one file per case: <case>.pt / .npy / .h5 holding an
              (n_tiles, d) array (h5 key 'features' or 'feats')
  --patients  CSV with columns: case, label, and optional fold (0-4)
If 'fold' is missing, repeated stratified 5-fold CV (10 repeats) is used.

Usage:
  python run_heads_on_raw_features.py --features /gpfs/.../features/uni \
      --patients /gpfs/.../labels/patients.csv --out uni_raw_results.csv
"""
import argparse, glob, os, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss

warnings.filterwarnings("ignore"); SEED = 2026

def read_tiles(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy": return np.load(path)
    if ext == ".pt":
        import torch; t = torch.load(path, map_location="cpu")
        if isinstance(t, dict): t = t.get("features", t.get("feats", next(iter(t.values()))))
        return t.float().numpy() if hasattr(t, "numpy") else np.asarray(t)
    if ext in (".h5", ".hdf5"):
        import h5py
        with h5py.File(path, "r") as f:
            return f["features"][:] if "features" in f else f["feats"][:]
    raise ValueError(path)

def pooled_vectors(feat_dir, cases):
    X, keep = [], []
    for c in cases:
        hits = [p for p in glob.glob(os.path.join(feat_dir, f"{c}*")) if os.path.splitext(p)[1].lower() in (".pt", ".npy", ".h5", ".hdf5")]
        if not hits: print("missing features:", c); continue
        T = np.vstack([read_tiles(h) for h in hits])
        X.append(np.concatenate([T.mean(0), T.std(0)])); keep.append(c)
    return np.array(X), keep

def heads():
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    return {
        "LR_L2_innerCV": lambda: make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 12), cv=inner, scoring="roc_auc", max_iter=5000)),
        "PCA16+LR": lambda: make_pipeline(StandardScaler(), PCA(16, random_state=SEED), LogisticRegression(C=0.1, max_iter=5000)),
        "LDA_shrinkage": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        "kNN5_cosine": lambda: KNeighborsClassifier(5, metric="cosine", weights="distance"),
        "RandomForest": lambda: RandomForestClassifier(500, max_depth=3, min_samples_leaf=2, class_weight="balanced", random_state=SEED),
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True); ap.add_argument("--patients", required=True)
    ap.add_argument("--out", default="raw_feature_results.csv"); a = ap.parse_args()
    pts = pd.read_csv(a.patients)
    X, keep = pooled_vectors(a.features, pts.case.astype(str).tolist())
    pts = pts.set_index(pts.case.astype(str)).loc[keep]; y = pts.label.values.astype(int)
    print(f"{len(y)} cases, {y.sum()} positive, feature dim {X.shape[1]}")
    if "fold" in pts.columns:
        splits = [[(np.where(pts.fold.values != k)[0], np.where(pts.fold.values == k)[0]) for k in sorted(pts.fold.unique())]]
    else:
        rs = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
        allsp = list(rs.split(X, y)); splits = [allsp[i:i + 5] for i in range(0, len(allsp), 5)]
    rows = []
    for name, mk in heads().items():
        aucs, bals, briers = [], [], []
        for rep in splits:
            p = np.zeros(len(y))
            for tr, te in rep: p[te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            aucs.append(roc_auc_score(y, p)); bals.append(balanced_accuracy_score(y, p >= .5)); briers.append(brier_score_loss(y, p))
        rows.append({"head": name, "AUC_mean": np.mean(aucs), "AUC_sd_over_repeats": np.std(aucs),
                     "bal_acc": np.mean(bals), "Brier": np.mean(briers), "Brier_const": brier_score_loss(y, np.full(len(y), y.mean()))})
    r = pd.DataFrame(rows).round(3).sort_values("AUC_mean", ascending=False); r.to_csv(a.out, index=False); print(r.to_string(index=False))
