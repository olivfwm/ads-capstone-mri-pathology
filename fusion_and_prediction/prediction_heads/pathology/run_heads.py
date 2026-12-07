"""
Prediction-head experiments on fold-wise ABMIL slide embeddings (UNI and CONCH).

Leakage rule: emb_fold{k}.npz was produced by the ABMIL trained on fold k's
'train' patients, so for fold k every head is fit on fold-k 'train' rows only
and scored on fold-k 'test' rows only. Out-of-fold (OOF) predictions are then
pooled across the 5 folds for evaluation.

Usage:  python run_heads.py --root <embeddings folder>
Outputs (in the same folder as this script):
  results_summary.csv   pooled metrics per (encoder, head)
  results_by_fold.csv   per-fold AUC
  oof_all_heads.csv     every OOF prediction
"""
import argparse, os, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss, average_precision_score, f1_score

warnings.filterwarnings("ignore")
SEED = 2026

def heads():
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    return {
        "LR_L2_innerCV": lambda: make_pipeline(StandardScaler(), LogisticRegressionCV(
            Cs=np.logspace(-4, 1, 12), cv=inner, scoring="roc_auc", max_iter=5000)),
        "LR_L2_strong(C=0.01)": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000)),
        "PCA8+LR": lambda: make_pipeline(StandardScaler(), PCA(8, random_state=SEED), LogisticRegression(C=0.1, max_iter=5000)),
        "LDA_shrinkage": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        "LinearSVM": lambda: make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.01, probability=True, random_state=SEED)),
        "kNN5_cosine": lambda: KNeighborsClassifier(5, metric="cosine", weights="distance"),
        "RandomForest": lambda: RandomForestClassifier(500, max_depth=3, min_samples_leaf=2, class_weight="balanced", random_state=SEED),
    }

def load(root, enc, k):
    z = np.load(os.path.join(root, enc, f"emb_fold{k}.npz"))
    return pd.DataFrame({"case": z["cases"], "split": z["split"], "label": z["label"], "abmil_prob": z["prob"]}), z["emb"]

def run_encoder(root, enc):
    rows = []
    for k in range(5):
        meta, X = load(root, enc, k)
        tr = (meta.split == "train").values; te = ~tr
        y = meta.label.values
        rows.append(pd.DataFrame({"encoder": enc, "head": "ABMIL_original", "fold": k,
                                  "case": meta.case[te], "target": y[te], "prob": meta.abmil_prob[te]}))
        for name, mk in heads().items():
            m = mk().fit(X[tr], y[tr])
            rows.append(pd.DataFrame({"encoder": enc, "head": name, "fold": k,
                                      "case": meta.case[te], "target": y[te], "prob": m.predict_proba(X[te])[:, 1]}))
    return pd.concat(rows)

def run_fusion(root):
    rows = []
    for k in range(5):
        mu, Xu = load(root, "uni_v1", k); mc, Xc = load(root, "conch_v1", k)
        common = sorted(set(mu.case) & set(mc.case))
        iu = [mu.index[mu.case == c][0] for c in common]; ic = [mc.index[mc.case == c][0] for c in common]
        mu, mc = mu.loc[iu].reset_index(drop=True), mc.loc[ic].reset_index(drop=True)
        assert (mu.split.values == mc.split.values).all() and (mu.label.values == mc.label.values).all()
        X = np.hstack([normalize(Xu[iu]), normalize(Xc[ic])]); y = mu.label.values
        tr = (mu.split == "train").values; te = ~tr
        rows.append(pd.DataFrame({"encoder": "UNI+CONCH", "head": "avg_ABMIL_probs", "fold": k, "case": mu.case[te],
                                  "target": y[te], "prob": (mu.abmil_prob[te].values + mc.abmil_prob[te].values) / 2}))
        for name in ["LR_L2_innerCV", "LR_L2_strong(C=0.01)", "PCA8+LR"]:
            m = heads()[name]().fit(X[tr], y[tr])
            rows.append(pd.DataFrame({"encoder": "UNI+CONCH", "head": "concat_" + name, "fold": k, "case": mu.case[te],
                                      "target": y[te], "prob": m.predict_proba(X[te])[:, 1]}))
    return pd.concat(rows)

def summarize(oof, n_boot=2000, n_perm=2000):
    rng = np.random.default_rng(SEED); out = []
    for (enc, head), g in oof.groupby(["encoder", "head"], sort=False):
        y, p = g.target.values, g.prob.values; yh = (p >= 0.5).astype(int)
        auc = roc_auc_score(y, p)
        boots = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i])) == 2: boots.append(roc_auc_score(y[i], p[i]))
        perm = np.array([roc_auc_score(rng.permutation(y), p) for _ in range(n_perm)])
        out.append({"encoder": enc, "head": head, "n": len(y), "n_pos": int(y.sum()),
                    "AUC": round(auc, 3), "AUC_CI_low": round(np.percentile(boots, 2.5), 3),
                    "AUC_CI_high": round(np.percentile(boots, 97.5), 3),
                    "perm_p": round((np.sum(perm >= auc) + 1) / (n_perm + 1), 3),
                    "AP": round(average_precision_score(y, p), 3), "prevalence": round(y.mean(), 3),
                    "bal_acc": round(balanced_accuracy_score(y, yh), 3), "macro_F1": round(f1_score(y, yh, average="macro"), 3),
                    "sens": f"{int(((yh==1)&(y==1)).sum())}/{int(y.sum())}", "spec": f"{int(((yh==0)&(y==0)).sum())}/{int((1-y).sum())}",
                    "Brier": round(brier_score_loss(y, p), 3), "Brier_const": round(brier_score_loss(y, np.full(len(y), y.mean())), 3),
                    "pct_extreme": round(np.mean((p < .05) | (p > .95)), 2)})
    return pd.DataFrame(out)

def by_fold(oof):
    r = []
    for (enc, head, k), g in oof.groupby(["encoder", "head", "fold"], sort=False):
        r.append({"encoder": enc, "head": head, "fold": k, "n": len(g), "n_pos": int(g.target.sum()),
                  "AUC": round(roc_auc_score(g.target, g.prob), 3) if g.target.nunique() == 2 else np.nan})
    return pd.DataFrame(r)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args(); here = os.path.dirname(os.path.abspath(__file__))
    oof = pd.concat([run_encoder(a.root, "uni_v1"), run_encoder(a.root, "conch_v1"), run_fusion(a.root)])
    oof.to_csv(os.path.join(here, "oof_all_heads.csv"), index=False)
    s = summarize(oof).sort_values(["encoder", "AUC"], ascending=[True, False])
    s.to_csv(os.path.join(here, "results_summary.csv"), index=False)
    by_fold(oof).to_csv(os.path.join(here, "results_by_fold.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(s.to_string(index=False))
