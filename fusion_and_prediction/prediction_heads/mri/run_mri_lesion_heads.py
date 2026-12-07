"""
Lesion-level MRI prediction heads: ISUP GG1 vs GG2+ per lesion.

Needs:  lesion_labels.csv  (copy of lesion_labels_TEMPLATE.csv with grade_group filled in, 1-5)
Data:   ../mri_embeddings/mri_emb_lesion_fold{k}.csv (32-d lesion embeddings from MRI fold-model k)

Folds come from the embedding files: for fold k, heads are fit on lesions whose patient is
split=='train' in fold-model k's CSV and scored on split=='test' lesions. All lesions of a
patient stay together. Lesions without a grade are skipped.

Heads: L2 logistic regression (inner patient-grouped CV for C), L2 LR C=0.1, shrinkage LDA,
cosine kNN, shallow random forest; each with and without log lesion volume.
Metrics: lesion AUC (patient-cluster bootstrap 95% CI), permutation p, balanced accuracy,
sensitivity/specificity, Brier vs constant, within-patient ranking (top-scored lesion = max grade).

Usage: python run_mri_lesion_heads.py --root <embeddings folder> --labels lesion_labels.csv
"""
import argparse, os, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss

warnings.filterwarnings("ignore"); SEED = 2026; rng = np.random.default_rng(SEED)

def heads(inner_splits):
    return {
        "LR_innerCV": lambda: make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=inner_splits, scoring="roc_auc", max_iter=5000)),
        "LR_C0.1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
        "LDA_shrink": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        "kNN7_cos": lambda: KNeighborsClassifier(7, metric="cosine", weights="distance"),
        "RF": lambda: RandomForestClassifier(500, max_depth=3, min_samples_leaf=3, class_weight="balanced", random_state=SEED),
    }

def cluster_boot_auc(d, col, n=2000):
    pats = d.cid.unique(); out = []
    for _ in range(n):
        s = pd.concat([d[d.cid == p] for p in rng.choice(pats, len(pats))])
        if s.y.nunique() == 2: out.append(roc_auc_score(s.y, s[col]))
    return np.percentile(out, [2.5, 97.5])

def rank_score(d, col):
    hits = tot = 0
    for _, g in d.groupby("cid"):
        if len(g) < 2: continue
        tot += 1; hits += g.grade_group.iloc[g[col].values.argmax()] == g.grade_group.max()
    return hits, tot

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--labels", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "lesion_labels.csv"))
    a = ap.parse_args(); here = os.path.dirname(os.path.abspath(__file__))
    lab = pd.read_csv(a.labels).dropna(subset=["grade_group"])
    lab = lab[lab.grade_group.astype(str).str.strip() != ""]; lab["grade_group"] = lab.grade_group.astype(int)
    lab["y"] = (lab.grade_group >= 2).astype(int)
    print(f"labelled lesions: {len(lab)} | GG1: {(lab.y==0).sum()} | GG2+: {lab.y.sum()} | patients: {lab.cid.nunique()}")
    rows = []
    for k in range(5):
        df = pd.read_csv(os.path.join(a.root, "mri_embeddings", f"mri_emb_lesion_fold{k}.csv")).merge(lab[["lesion_id", "grade_group", "y"]], on="lesion_id")
        E = [c for c in df.columns if c.startswith("e") and c[1:].isdigit()]
        tr, te = df[df.split == "train"], df[df.split == "test"]
        for feats, fx in [("emb", lambda x: x[E].values), ("emb+logvol", lambda x: np.c_[x[E].values, np.log1p(x.n_vox.values)])]:
            inner = list(GroupKFold(3).split(fx(tr), tr.y, groups=tr.cid.values))   # patient-grouped inner CV
            for hn, mk in heads(inner).items():
                m = mk().fit(fx(tr), tr.y)
                rows.append(te[["cid", "lesion_id", "grade_group", "y"]].assign(fold=k, model=f"{hn}|{feats}", prob=m.predict_proba(fx(te))[:, 1],
                                                                               train_auc=roc_auc_score(tr.y, m.predict_proba(fx(tr))[:, 1])))
        rows.append(te[["cid", "lesion_id", "grade_group", "y"]].assign(fold=k, model="volume_only", prob=np.log1p(te.n_vox.values), train_auc=np.nan))
    oof = pd.concat(rows); oof.to_csv(os.path.join(here, "mri_lesion_oof.csv"), index=False)
    res = []
    for mname, d in oof.groupby("model"):
        auc = roc_auc_score(d.y, d.prob); lo, hi = cluster_boot_auc(d, "prob")
        perm = np.array([roc_auc_score(rng.permutation(d.y.values), d.prob) for _ in range(1000)])
        yh = (d.prob >= 0.5).astype(int); h, t = rank_score(d, "prob")
        res.append({"model": mname, "n_lesions": len(d), "AUC": round(auc, 3), "CI_low": round(lo, 3), "CI_high": round(hi, 3),
                    "perm_p": round((np.sum(perm >= auc) + 1) / 1001, 3),
                    "bal_acc": round(balanced_accuracy_score(d.y, yh), 3) if mname != "volume_only" else np.nan,
                    "sens": f"{int(((yh==1)&(d.y==1)).sum())}/{int(d.y.sum())}", "spec": f"{int(((yh==0)&(d.y==0)).sum())}/{int((1-d.y).sum())}",
                    "Brier": round(brier_score_loss(d.y, d.prob), 3) if mname != "volume_only" else np.nan,
                    "Brier_const": round(brier_score_loss(d.y, np.full(len(d), d.y.mean())), 3),
                    "index_lesion_hits": f"{h}/{t}", "train_AUC_mean": round(d.groupby("fold").train_auc.first().mean(), 3)})
    r = pd.DataFrame(res).sort_values("AUC", ascending=False); r.to_csv(os.path.join(here, "mri_lesion_results.csv"), index=False)
    pd.set_option("display.width", 250); print(r.to_string(index=False))
