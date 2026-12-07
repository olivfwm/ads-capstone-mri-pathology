"""
MRI-only baseline for the fusion comparison (patient level, Olivia's folds).
Target: target_gg3plus from patients.csv. Same classifier and no tuning for both feature sets.
  A) ADC / T2 summary statistics of each patient's outlined cancer lesions
  B) nnU-Net embeddings (each fold's own model)
Run:  python mri_baseline.py
"""
import os, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

TABLE = os.environ.get("TABLE", "/gpfs/data/torcasso-lab/PERSONAL/olivia/shared/patients.csv")
FEAT = os.path.expanduser(os.environ.get("FEAT", "~/mri_out/mri_lesion_features_v2.csv"))
EMB = os.path.expanduser(os.environ.get("EMB", "~/mri_out/embeddings"))
OUT = os.path.expanduser(os.environ.get("OUT", "~/mri_out"))

def to_case(f):
    m = re.search(r"(irb\d+)_pat(\d+)", str(f))
    return f"Prostate_{m.group(1)}_{m.group(2)}" if m else None

t = pd.read_csv(TABLE)
t["cid"] = t["mri_file"].map(to_case)
t = t[t["fold"] >= 0][["cid", "fold", "target_gg3plus"]].rename(columns={"target_gg3plus": "y"})

f = pd.read_csv(FEAT, dtype={"patient": str})
f = f[(f["kind"] == "cancer") & f["t2z_mean"].notna()].copy()
f["cid"] = "Prostate_" + f["study"] + "_" + f["patient"]
g = f.groupby("cid").agg(adc_min=("adc_mean", "min"), adc_avg=("adc_mean", "mean"),
                         t2_min=("t2z_mean", "min"), t2_avg=("t2z_mean", "mean"),
                         n_les=("lesion_id", "count")).reset_index()
stats_cols = ["adc_min", "adc_avg", "t2_min", "t2_avg", "n_les"]

def model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C,
                         class_weight="balanced", max_iter=5000))

def folds_stats():
    D = t.merge(g, on="cid")
    for k in range(5):
        yield k, D[D["fold"] != k], D[D["fold"] == k], stats_cols

def folds_emb():
    for k in range(5):
        z = np.load(f"{EMB}/emb_fold{k}.npz", allow_pickle=True)
        cols = [f"e{j}" for j in range(z["emb"].shape[1])]
        E = pd.DataFrame(z["emb"], columns=cols)
        E["cid"], E["split"] = z["case_id"], z["split"]
        E = E.merge(t[["cid", "y"]], on="cid")
        yield k, E[E["split"] == "train"], E[E["split"] == "test"], cols

def evaluate(name, gen, C, rng):
    P = []
    for k, tr, te, cols in gen:
        m = model(C).fit(tr[cols].values, tr["y"].values)
        P.append(pd.DataFrame({"cid": te["cid"].values, "fold": k, "y": te["y"].values,
                               "p": m.predict_proba(te[cols].values)[:, 1]}))
    P = pd.concat(P, ignore_index=True)
    auc = roc_auc_score(P["y"], P["p"])
    bal = balanced_accuracy_score(P["y"], P["p"] > 0.5)
    boots = []
    for _ in range(1000):
        s = P.sample(len(P), replace=True, random_state=int(rng.integers(1e9)))
        if s["y"].nunique() == 2:
            boots.append(roc_auc_score(s["y"], s["p"]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    P["model"] = name
    return P, dict(model=name, n=len(P), pos=int(P["y"].sum()), auc=round(auc, 3),
                   auc_lo=round(lo, 3), auc_hi=round(hi, 3), balanced_acc=round(bal, 3))

rng = np.random.default_rng(0)
res, preds = [], []
for name, gen, C in [("MRI stats (ADC, T2)", folds_stats(), 1.0), ("nnU-Net embeddings", folds_emb(), 0.1)]:
    P, r = evaluate(name, gen, C, rng)
    preds.append(P); res.append(r)
R = pd.DataFrame(res)
print(R.to_string(index=False))
print("share of positives:", round(preds[0]["y"].mean(), 3))
R.to_csv(f"{OUT}/mri_baseline_results.csv", index=False)
pd.concat(preds).to_csv(f"{OUT}/mri_baseline_predictions.csv", index=False)
print("saved results and predictions to", OUT)
