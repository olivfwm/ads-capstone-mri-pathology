"""
Add MRI-only predictions to the embedding files, in Olivia's layout (cases, emb, split, prob, label).
For fold k:
  - test rows:  probability from a model fit on all of fold k's training rows
  - train rows: out-of-fold probabilities (inner 5-fold CV inside the training rows), so a later
                late-fusion stage is not trained on in-sample predictions
Same classifier and fixed settings as mri_baseline.py (no tuning).
Run:  python mri_predictions.py
"""
import os, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

TABLE = os.environ.get("TABLE", "/gpfs/data/torcasso-lab/PERSONAL/olivia/shared/patients.csv")
EMB = os.path.expanduser(os.environ.get("EMB", "~/mri_out/embeddings"))
OUT = os.path.expanduser(os.environ.get("OUT", "~/mri_out/embeddings_with_pred"))
os.makedirs(OUT, exist_ok=True)

def to_case(f):
    m = re.search(r"(irb\d+)_pat(\d+)", str(f))
    return f"Prostate_{m.group(1)}_{m.group(2)}" if m else None

t = pd.read_csv(TABLE)
t["cid"] = t["mri_file"].map(to_case)
y_of = dict(zip(t["cid"], t["target_gg3plus"]))

def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))

test_y, test_p = [], []
for k in range(5):
    z = np.load(f"{EMB}/emb_fold{k}.npz", allow_pickle=True)
    X, split, cid = z["emb"], z["split"], z["case_id"]
    y = np.array([y_of[c] for c in cid], dtype=int)
    tr, te = split == "train", split == "test"
    prob = np.zeros(len(cid))
    inner = StratifiedKFold(5, shuffle=True, random_state=0)
    prob[tr] = cross_val_predict(model(), X[tr], y[tr], cv=inner, method="predict_proba")[:, 1]
    prob[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    np.savez(f"{OUT}/pred_fold{k}.npz", cases=z["cases"], case_id=cid, emb=X, split=split,
             prob=prob.astype(np.float32), label=y)
    test_y += list(y[te]); test_p += list(prob[te])
    print(f"fold {k}: {tr.sum()} train, {te.sum()} test saved")
print("pooled test AUC (embeddings):", round(roc_auc_score(test_y, test_p), 3), "n =", len(test_y))
print("saved to", OUT)
