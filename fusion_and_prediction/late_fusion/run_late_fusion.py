"""
Late fusion of pathology (UNI or CONCH ABMIL) and MRI predictions, patient level.

Labels: patients.csv -> target_gg3plus (patient max ISUP grade group >= 3), usable==1, fold.
Data (relative to --root, the embeddings folder):
  uni_v1/emb_fold{k}.npz, conch_v1/emb_fold{k}.npz   pathology ABMIL outputs (+ labels)
  mri_embeddings/mri_emb_lesion_fold{k}.csv          32-d lesion embeddings from MRI fold-model k

Steps
 1. Pathology probability per patient = the original ABMIL out-of-fold (test) probability.
 2. MRI probability per patient: lesion embeddings from fold-model k are pooled per
    patient (mean / max / volume-weighted mean / largest lesion); a head is fit on
    fold-k train patients and scores fold-k test patients.
 3. Late fusion of the two out-of-fold probabilities:
      - fixed rules (no tuning): mean of probabilities, mean of logits, rank average,
        max, min (geometric-style "both agree")
      - tuned rules, chosen leave-one-fold-out (fold k's weight/threshold come only
        from the other 4 folds' out-of-fold predictions, so fold k labels are unused):
        weighted average w*p_path + (1-w)*p_mri, logistic stacking on logits,
        Platt-calibrated then averaged
 4. Thresholds: 0.5, and a Youden-J threshold chosen leave-one-fold-out.
 5. Metrics: AUC + bootstrap 95% CI, permutation p, paired bootstrap of the AUC
    difference vs. the better single modality, balanced accuracy, sens/spec, Brier.

Usage: python run_late_fusion.py --root <embeddings folder>
"""
import argparse, os, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss, roc_curve

warnings.filterwarnings("ignore"); SEED = 2026; EPS = 1e-4
rng = np.random.default_rng(SEED)

def to_mri(c):
    return ("Prostate_irb13_" + c.split("-")[-1]) if c.startswith("13-0756-") else ("Prostate_irb18_" + c.split("-")[-1].zfill(3))

def logit(p): p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))

# ---------- pathology ----------
def path_oof(root, enc):
    rows, train_sets = [], {}
    for k in range(5):
        z = np.load(os.path.join(root, enc, f"emb_fold{k}.npz"))
        for c, s, l, p in zip(z["cases"], z["split"], z["label"], z["prob"]):
            if s == "test": rows.append({"cid": to_mri(str(c)), "fold": k, "y": int(l), f"p_{enc}": float(p)})
    return pd.DataFrame(rows)

# ---------- MRI ----------
POOLS = ["mean", "max", "volw_mean", "largest"]
def pool(df, how):
    E = [c for c in df.columns if c.startswith("e") and c[1:].isdigit()]
    out = {}
    for cid, g in df.groupby("cid"):
        X = g[E].values
        if how == "mean": v = X.mean(0)
        elif how == "max": v = X.max(0)
        elif how == "volw_mean": w = g.n_vox.values.astype(float); v = (X * w[:, None]).sum(0) / w.sum()
        elif how == "largest": v = X[np.argmax(g.n_vox.values)]
        out[cid] = np.concatenate([v, [np.log1p(g.n_vox.sum()), len(g)]])   # + total volume, lesion count
    return out

MRI_HEADS = {
    "LR_innerCV": lambda: make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=np.logspace(-3, 1, 9), cv=StratifiedKFold(3, shuffle=True, random_state=SEED), scoring="roc_auc", max_iter=5000)),
    "LR_C0.1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
    "RF": lambda: RandomForestClassifier(500, max_depth=3, min_samples_leaf=2, class_weight="balanced", random_state=SEED),
}

def mri_oof(root, labels):
    """Train/test membership is read from each fold-model's own CSV (split column),
    so fold-k MRI predictions only use patients that MRI encoder k did not train on.
    labels: DataFrame cid, y (used for y only)."""
    res = {}
    y_of = labels.set_index("cid").y
    for k in range(5):
        df = pd.read_csv(os.path.join(root, "mri_embeddings", f"mri_emb_lesion_fold{k}.csv"))
        split = df.groupby("cid").split.first()
        tr_all = [c for c in split.index if split[c] == "train" and c in y_of.index]
        te_all = [c for c in split.index if split[c] == "test" and c in y_of.index]
        for how in POOLS:
            P = pool(df, how)
            Xtr, ytr = np.array([P[c] for c in tr_all]), y_of[tr_all].values
            Xte = np.array([P[c] for c in te_all])
            for hn, mk in MRI_HEADS.items():
                m = mk().fit(Xtr, ytr)
                for c, p in zip(te_all, m.predict_proba(Xte)[:, 1]):
                    res.setdefault(f"mri_{how}_{hn}", {})[c] = p
                res.setdefault("_fold", {}).update({c: k for c in te_all})
                res.setdefault(f"_train_auc_{how}_{hn}", []).append(roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1]))
    return res

# ---------- fusion rules ----------
def rank01(x): return (pd.Series(x).rank().values - 1) / (len(x) - 1)

def lofo(d, a, b, fit_fn, apply_fn):
    """Leave-one-fold-out: params from other folds' OOF rows, applied to fold k."""
    out = np.zeros(len(d))
    for k in sorted(d.fold.unique()):
        o, t = d.fold != k, d.fold == k
        prm = fit_fn(d.loc[o, a].values, d.loc[o, b].values, d.loc[o, "y"].values)
        out[t.values] = apply_fn(d.loc[t, a].values, d.loc[t, b].values, prm)
    return out

def fit_w(pa, pb, y):
    ws = np.round(np.arange(0, 1.01, 0.1), 2)
    aucs = [roc_auc_score(y, w * pa + (1 - w) * pb) for w in ws]
    return ws[int(np.argmax(aucs))]
def fit_stack(pa, pb, y):
    return LogisticRegression(C=1.0).fit(np.c_[logit(pa), logit(pb)], y)
def fit_platt(pa, pb, y):
    return (LogisticRegression(C=1.0).fit(logit(pa)[:, None], y), LogisticRegression(C=1.0).fit(logit(pb)[:, None], y))

def youden_lofo(d, col):
    thr = np.zeros(len(d))
    for k in sorted(d.fold.unique()):
        o, t = d.fold != k, d.fold == k
        fpr, tpr, th = roc_curve(d.loc[o, "y"], d.loc[o, col])
        thr[t.values] = th[np.argmax(tpr - fpr)]
    return thr

def fusion_columns(d, a, b):
    pa, pb = d[a].values, d[b].values
    tag = f"{a.replace('p_','')}+MRI"
    d[f"{tag}|mean_prob"] = (pa + pb) / 2
    d[f"{tag}|mean_logit"] = 1 / (1 + np.exp(-(logit(pa) + logit(pb)) / 2))
    d[f"{tag}|rank_avg"] = (rank01(pa) + rank01(pb)) / 2
    d[f"{tag}|max"] = np.maximum(pa, pb)
    d[f"{tag}|min"] = np.minimum(pa, pb)
    d[f"{tag}|weighted_LOFO"] = lofo(d, a, b, fit_w, lambda x, y, w: w * x + (1 - w) * y)
    d[f"{tag}|stack_LR_LOFO"] = lofo(d, a, b, fit_stack, lambda x, y, m: m.predict_proba(np.c_[logit(x), logit(y)])[:, 1])
    d[f"{tag}|platt_avg_LOFO"] = lofo(d, a, b, fit_platt, lambda x, y, m: (m[0].predict_proba(logit(x)[:, None])[:, 1] + m[1].predict_proba(logit(y)[:, None])[:, 1]) / 2)
    # weights chosen per held-out fold (for reporting)
    ws = [fit_w(d.loc[d.fold != k, a].values, d.loc[d.fold != k, b].values, d.loc[d.fold != k, "y"].values) for k in sorted(d.fold.unique())]
    return ws

# ---------- metrics ----------
def boot_auc(y, p, n=1000):
    b = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: b.append(roc_auc_score(y[i], p[i]))
    return np.percentile(b, [2.5, 97.5])

def paired_diff(y, p1, p2, n=1000):
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: diffs.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    diffs = np.array(diffs); return np.mean(diffs), np.percentile(diffs, [2.5, 97.5]), np.mean(diffs <= 0)

def metrics(d, col, ref_col=None):
    y, p = d.y.values, d[col].values
    auc = roc_auc_score(y, p); lo, hi = boot_auc(y, p)
    perm = np.array([roc_auc_score(rng.permutation(y), p) for _ in range(1000)])
    r = {"model": col, "n": len(y), "n_pos": int(y.sum()), "AUC": round(auc, 3), "CI_low": round(lo, 3), "CI_high": round(hi, 3),
         "perm_p": round((np.sum(perm >= auc) + 1) / 1001, 3)}
    for name, thr in [("t0.5", np.full(len(y), 0.5)), ("tYouden_LOFO", youden_lofo(d, col))]:
        yh = (p >= thr).astype(int)
        r[f"balacc_{name}"] = round(balanced_accuracy_score(y, yh), 3)
        r[f"sens_{name}"] = f"{int(((yh==1)&(y==1)).sum())}/{int(y.sum())}"
        r[f"spec_{name}"] = f"{int(((yh==0)&(y==0)).sum())}/{int((1-y).sum())}"
    r["Brier"] = round(brier_score_loss(y, np.clip(p, 0, 1)), 3) if "rank_avg" not in col else np.nan
    if ref_col:
        m, ci, pv = paired_diff(y, p, d[ref_col].values)
        r.update({"dAUC_vs_best_single": round(m, 3), "dAUC_CI": f"[{ci[0]:.3f}, {ci[1]:.3f}]", "p_no_gain": round(pv, 3)})
    return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    a = ap.parse_args(); here = os.path.dirname(os.path.abspath(__file__))
    uni, conch = path_oof(a.root, "uni_v1"), path_oof(a.root, "conch_v1")
    # labels/folds from patients.csv: target = target_gg3plus (max grade group >= 3), usable patients only
    pts = pd.read_csv(os.path.join(a.root, "patients.csv"))
    pts = pts[pts.usable == 1].copy()
    pts["cid"] = pts.apply(lambda r: f"Prostate_irb{int(r.irb)}_{int(r.case):03d}", axis=1)
    labels = pts[["cid", "fold"]].assign(y=pts.target_gg3plus.astype(int).values)
    chk = uni.merge(labels, on="cid", suffixes=("", "_csv"))
    assert (chk.y == chk.y_csv).all(), "pathology labels disagree with patients.csv"
    if not (chk.fold == chk.fold_csv).all(): print("NOTE: patients.csv folds differ from embedding folds; embedding folds are used")
    print(f"usable patients: {len(labels)}, GG3+: {labels.y.sum()}; with pathology: {len(uni)}")
    mri = mri_oof(a.root, labels)
    labels = labels.drop(columns="fold").assign(fold=labels.cid.map(mri["_fold"]))   # fold = MRI embedding test fold

    # --- MRI-only comparison ---
    mri_all = labels.copy()
    for key, vals in mri.items():
        if not key.startswith("_"): mri_all[key] = mri_all.cid.map(vals)
    mri_all = mri_all.dropna(subset=[k for k in mri if not k.startswith("_")])
    print(f"patients with MRI predictions: {len(mri_all)}")
    base = mri_all.merge(uni[["cid", "fold", "p_uni_v1"]], on="cid", suffixes=("", "_path"))
    assert (base.fold == base.fold_path).all(), "MRI and pathology embedding folds disagree"
    base = base.drop(columns="fold_path").merge(conch[["cid", "p_conch_v1"]], on="cid", how="left")
    mri_rows = []
    for key in [k for k in mri if not k.startswith("_")]:
        r = metrics(mri_all, key); r["AUC_on_path_overlap"] = round(roc_auc_score(base.y, base[key]), 3); how_head = key.replace("mri_", "")
        r["train_AUC_mean"] = round(np.mean(mri[f"_train_auc_{how_head}"]), 3); mri_rows.append(r)
    mri_tab = pd.DataFrame(mri_rows).sort_values("AUC", ascending=False)
    PRIMARY_MRI = "mri_mean_LR_innerCV"   # pre-specified primary MRI model (no selection on test AUC)
    best_mri = mri_tab.iloc[0]["model"]

    all_rows, weights = [], {}
    for path in ["p_uni_v1", "p_conch_v1"]:
        for mcol in sorted({PRIMARY_MRI, best_mri}):
            d = base.dropna(subset=[path]).copy()
            d = d[["cid", "fold", "y", path, mcol]].copy()
            ws = fusion_columns(d, path, mcol)
            weights[f"{path}+{mcol}"] = ws
            ref = path if roc_auc_score(d.y, d[path]) >= roc_auc_score(d.y, d[mcol]) else mcol
            for col in [path, mcol] + [c for c in d.columns if "|" in c]:
                r = metrics(d, col, ref_col=None if col in (path, mcol) else ref)
                r["pathology"] = path.replace("p_", ""); r["mri_model"] = mcol; all_rows.append(r)
            d.to_csv(os.path.join(here, f"oof_{path.replace('p_','')}__{mcol}.csv"), index=False)

    res = pd.DataFrame(all_rows)
    res.to_csv(os.path.join(here, "late_fusion_results.csv"), index=False)
    mri_tab.to_csv(os.path.join(here, "mri_only_results.csv"), index=False)
    pd.Series({k: str(v) for k, v in weights.items()}).to_csv(os.path.join(here, "lofo_weights_per_fold.csv"), header=["w_path_per_fold"])
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print("=== MRI only ==="); print(mri_tab[["model", "n", "AUC", "CI_low", "CI_high", "perm_p", "AUC_on_path_overlap", "balacc_t0.5", "Brier", "train_AUC_mean"]].to_string(index=False))
    print("\nprimary MRI:", PRIMARY_MRI, "| best MRI by OOF AUC:", best_mri)
    print("\n=== Late fusion ===")
    print(res[["pathology", "mri_model", "model", "n", "AUC", "CI_low", "CI_high", "perm_p", "balacc_t0.5", "balacc_tYouden_LOFO", "sens_tYouden_LOFO", "spec_tYouden_LOFO", "Brier", "dAUC_vs_best_single", "dAUC_CI", "p_no_gain"]].to_string(index=False))
    print("\nLOFO weights on pathology, per held-out fold:"); [print(k, v) for k, v in weights.items()]
