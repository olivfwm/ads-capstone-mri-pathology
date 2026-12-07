"""
MRI-only prediction heads, patient level: GG2 vs GG3+ (patients.csv target_gg3plus, usable==1).

Data (relative to --root, the embeddings folder):
  patients.csv
  mri_embeddings/mri_emb_lesion_fold{k}.csv   32-d lesion embeddings from MRI fold-model k,
                                              with a train/test `split` column per patient
Leakage rule: for fold k, heads are fit only on fold-k *train* patients (as marked in that
fold-model's CSV) and scored on fold-k *test* patients. Out-of-fold predictions pooled over 5 folds.

Feature sets (per patient)
  pooled lesion embedding: mean / max / volume-weighted mean / largest lesion
  each with and without [log total lesion volume, lesion count]
  baseline: volume + count only (no embedding)
Heads: LR (inner-CV C), LR C=0.01, PCA(8)+LR, shrinkage LDA, linear SVM, cosine kNN(5), RF(depth 3)
Lesion-MIL variant: each lesion inherits its patient's label, LR is fit on lesions,
  patient score = max or mean of lesion probabilities.
Primary model (fixed before running): mean pool + volume/count + LR inner-CV.

Usage: python run_mri_patient_heads.py --root <embeddings folder> [--out <dir>]
"""
import argparse, os, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss

warnings.filterwarnings("ignore"); SEED = 2026
rng = np.random.default_rng(SEED)
PRIMARY = "mean+vol | LR_innerCV"

def cid_of(irb, case):
    return f"Prostate_irb13_{int(case)}" if int(irb) == 13 else f"Prostate_irb18_{int(case):03d}"

def heads(inner_cv):
    sc = StandardScaler
    return {
        "LR_innerCV": lambda: make_pipeline(sc(), LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=inner_cv,
                                                                       scoring="roc_auc", max_iter=5000)),
        "LR_C0.01": lambda: make_pipeline(sc(), LogisticRegression(C=0.01, max_iter=5000)),
        "PCA8_LR": lambda: make_pipeline(sc(), PCA(8, random_state=SEED), LogisticRegression(C=1.0, max_iter=5000)),
        "LDA_shrink": lambda: make_pipeline(sc(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        "LinearSVM": lambda: make_pipeline(sc(), LinearSVC(C=0.01, max_iter=20000)),
        "kNN5_cos": lambda: make_pipeline(sc(), KNeighborsClassifier(5, metric="cosine")),
        "RF": lambda: RandomForestClassifier(500, max_depth=3, min_samples_leaf=2, class_weight="balanced",
                                             random_state=SEED),
    }

def score(m, X):
    if hasattr(m, "predict_proba"): return m.predict_proba(X)[:, 1]
    d = m.decision_function(X); return 1 / (1 + np.exp(-d))   # SVM: squashed margin (ranking only)

def pool(g, E, how, vol):
    X = g[E].values
    if how == "mean": v = X.mean(0)
    elif how == "max": v = X.max(0)
    elif how == "volw_mean": w = g.n_vox.values.astype(float); v = (X * w[:, None]).sum(0) / w.sum()
    elif how == "largest": v = X[np.argmax(g.n_vox.values)]
    elif how == "none": v = np.zeros(0)
    extra = [np.log1p(g.n_vox.sum()), len(g)] if vol else []
    return np.concatenate([v, extra])

FEATS = [(f"{h}{'+vol' if vol else ''}", h, vol) for h in ["mean", "max", "volw_mean", "largest"] for vol in (False, True)]
FEATS.append(("volume_count_only", "none", True))

def boot_ci(y, p, n=2000):
    a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])

def perm_p(y, p, n=2000):
    obs = roc_auc_score(y, p)
    return (1 + sum(roc_auc_score(rng.permutation(y), p) >= obs for _ in range(n))) / (n + 1)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args(); out = a.out or os.path.join(a.root, "mri_patient_heads"); os.makedirs(out, exist_ok=True)

    pts = pd.read_csv(os.path.join(a.root, "patients.csv"))
    pts = pts[pts.usable == 1].copy(); pts["cid"] = [cid_of(i, c) for i, c in zip(pts.irb, pts.case)]
    y_of = pts.set_index("cid").target_gg3plus.astype(int)

    oof, folds, train_auc, by_fold = {}, {}, {}, []
    for k in range(5):
        df = pd.read_csv(os.path.join(a.root, "mri_embeddings", f"mri_emb_lesion_fold{k}.csv"))
        df = df[df.cid.isin(y_of.index)]
        E = [c for c in df.columns if c.startswith("e") and c[1:].isdigit()]
        split = df.groupby("cid").split.first()
        tr = sorted(split[split == "train"].index); te = sorted(split[split == "test"].index)
        ytr, yte = y_of[tr].values, y_of[te].values
        folds.update({c: k for c in te})
        inner = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(np.zeros(len(tr)), ytr))
        G = {c: g for c, g in df.groupby("cid")}
        for fname, how, vol in FEATS:
            Xtr = np.array([pool(G[c], E, how, vol) for c in tr]); Xte = np.array([pool(G[c], E, how, vol) for c in te])
            for hn, mk in heads(inner).items():
                if how == "none" and hn in ("PCA8_LR",): continue
                m = mk().fit(Xtr, ytr); key = f"{fname} | {hn}"
                p = score(m, Xte); oof.setdefault(key, {}).update(dict(zip(te, p)))
                train_auc.setdefault(key, []).append(roc_auc_score(ytr, score(m, Xtr)))
                if len(set(yte)) == 2: by_fold.append({"model": key, "fold": k, "n_test": len(te), "auc": roc_auc_score(yte, p)})
        # lesion-MIL: lesions inherit patient label
        L = df.copy(); L["y"] = L.cid.map(y_of)
        Ltr, Lte = L[L.cid.isin(tr)], L[L.cid.isin(te)]
        inner_l = list(GroupKFold(3).split(Ltr[E], Ltr.y, groups=Ltr.cid))
        for vol in (False, True):
            f = lambda D: np.column_stack([D[E].values] + ([np.log1p(D.n_vox.values)] if vol else []))
            m = heads(inner_l)["LR_innerCV"]().fit(f(Ltr), Ltr.y.values)
            for agg in ("max", "mean"):
                key = f"lesionMIL{'+vol' if vol else ''}_{agg} | LR_innerCV"
                s = pd.Series(score(m, f(Lte)), index=Lte.cid.values).groupby(level=0).agg(agg)
                oof.setdefault(key, {}).update(s.to_dict())
                st = pd.Series(score(m, f(Ltr)), index=Ltr.cid.values).groupby(level=0).agg(agg)
                train_auc.setdefault(key, []).append(roc_auc_score(y_of[st.index], st.values))

    rows = []
    prev = np.mean([y_of[c] for c in folds])
    for key, d in oof.items():
        cids = sorted(d); y = y_of[cids].values; p = np.array([d[c] for c in cids])
        lo, hi = boot_ci(y, p)
        rows.append({"model": key, "primary": key == PRIMARY, "n": len(y), "n_pos": int(y.sum()),
                     "auc": roc_auc_score(y, p), "ci_lo": lo, "ci_hi": hi, "perm_p": perm_p(y, p),
                     "bal_acc@0.5": balanced_accuracy_score(y, p >= 0.5),
                     "brier": brier_score_loss(y, np.clip(p, 0, 1)) if "SVM" not in key else np.nan,
                     "brier_const": brier_score_loss(y, np.full(len(y), prev)),
                     "mean_train_auc": np.mean(train_auc[key])})
    R = pd.DataFrame(rows).sort_values("auc", ascending=False)
    R.to_csv(os.path.join(out, "mri_heads_summary.csv"), index=False)
    pd.DataFrame(by_fold).to_csv(os.path.join(out, "mri_heads_by_fold.csv"), index=False)
    O = pd.DataFrame(oof); O.index.name = "cid"; O.insert(0, "fold", pd.Series(folds)); O.insert(0, "y", y_of[O.index])
    O.to_csv(os.path.join(out, "oof_mri_heads.csv"))
    pd.set_option("display.width", 200)
    print(R.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
