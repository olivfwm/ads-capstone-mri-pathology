"""
Evaluate contrastive fine-tuning of the nnU-Net (MRI) against the original embeddings.
Patient-level GG2 vs GG3+, out-of-fold over the same 5 folds (folds read from the embedding files).

Embedding sets (all exported in the original 32-d last-decoder-stage format unless noted):
  original    mri_embeddings/                 nnU-Net as trained (no contrastive step)
  CL-std      mri_uni/                        contrastive, last stage, lesion mean, standardized, proj 128
  CL-s2sd     mri_uni_s2sd/                   contrastive on 2nd-to-last stage + lesion SD (export: last stage)
  CL-s2sd-tf  mri_uni_s2sd/mri_trainfeat_*    the 128-d stage-2 [mean, SD] features the loss actually used
  CL-sup      mri_uni_sup/                    contrastive + supervised GG term (train labels only)
Pathology for fusion: frozen-embedding heads from prediction_heads/oof_all_heads.csv (UNI/CONCH v1, n=36).

Usage: python run_contrastive_eval.py --root <embeddings folder> --heads <run_mri_patient_heads.py> --out <dir>
"""
import argparse, os, sys, shutil, json, importlib.util
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

SEED = 2026; EPS = 1e-4
SETS = [("original", "mri_embeddings", "e"), ("CL-std", "mri_uni", "e"), ("CL-s2sd", "mri_uni_s2sd", "e"),
        ("CL-s2sd-trainfeat", "mri_uni_s2sd", "t"), ("CL-sup", "mri_uni_sup", "e")]
KEY = ["mean | LR_innerCV", "max | LR_innerCV", "mean+vol | LR_innerCV"]
PATH = [("uni_v1", "RandomForest"), ("conch_v1", "ABMIL_original"), ("uni_v1", "ABMIL_original")]

def rng(): return np.random.default_rng(SEED)
def logit(p): p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))
def boot(y, p, n=2000):
    r = rng(); a = [roc_auc_score(y[i], p[i]) for i in (r.integers(0, len(y), len(y)) for _ in range(n)) if len(set(y[i])) == 2]
    return np.percentile(a, [2.5, 97.5])
def perm(y, p, n=2000):
    r = rng(); o = roc_auc_score(y, p); return (1 + sum(roc_auc_score(r.permutation(y), p) >= o for _ in range(n))) / (n + 1)
def paired(y, p1, p2, n=2000):
    r = rng(); d = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    d = np.array(d); return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), float((d <= 0).mean())
def to_cid(c):
    return ("Prostate_irb13_" + c.split("-")[-1]) if c.startswith("13-0756-") else ("Prostate_irb18_" + c.split("-")[-1].zfill(3))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--heads", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); work = os.path.join(a.out, "_work"); os.makedirs(work, exist_ok=True)
    spec = importlib.util.spec_from_file_location("mh", a.heads); mh = importlib.util.module_from_spec(spec); spec.loader.exec_module(mh)
    pts = pd.read_csv(os.path.join(a.root, "patients.csv")); pts = pts[pts.usable == 1].copy()
    pts["cid"] = [mh.cid_of(i, c) for i, c in zip(pts.irb, pts.case)]; y_of = pts.set_index("cid").target_gg3plus.astype(int)
    irb_of = pts.set_index("cid").irb

    # ---- 1. full MRI-only head grid on every embedding set ----
    summ, oofs = {}, {}
    for name, d, pref in SETS:
        r = os.path.join(work, name); e = os.path.join(r, "mri_embeddings"); os.makedirs(e, exist_ok=True)
        shutil.copy(os.path.join(a.root, "patients.csv"), r)
        for k in range(5):
            src = os.path.join(a.root, d, f"mri_{'trainfeat' if pref == 't' else 'emb'}_lesion_fold{k}.csv")
            df = pd.read_csv(src)
            if pref == "t": df = df.rename(columns={c: "e" + c[1:] for c in df.columns if c.startswith("t") and c[1:].isdigit()})
            df.to_csv(os.path.join(e, f"mri_emb_lesion_fold{k}.csv"), index=False)
        o = os.path.join(r, "heads"); sys.argv = ["x", "--root", r, "--out", o]
        mh.rng = np.random.default_rng(SEED); mh.main()
        summ[name] = pd.read_csv(os.path.join(o, "mri_heads_summary.csv"))
        oofs[name] = pd.read_csv(os.path.join(o, "oof_mri_heads.csv")).set_index("cid")
        print(f"done {name}", flush=True)

    # Table A: key models per set + grid stats
    rows = []
    for name, *_ in SETS:
        S = summ[name].set_index("model")
        r = {"embedding set": name, "n": int(S.n.iloc[0])}
        for m in KEY:
            r[f"{m} AUC"] = S.loc[m, "auc"]; r[f"{m} CI"] = f"{S.loc[m,'ci_lo']:.2f}-{S.loc[m,'ci_hi']:.2f}"; r[f"{m} p"] = S.loc[m, "perm_p"]
        r["grid best model"] = S.auc.idxmax(); r["grid best AUC"] = S.auc.max(); r["grid median AUC"] = S.auc.median()
        r["grid models > 0.60"] = int((S.auc > 0.60).sum()); r["grid size"] = len(S); r["mean train AUC (key max|LR)"] = S.loc["max | LR_innerCV", "mean_train_auc"]
        rows.append(r)
    A = pd.DataFrame(rows); A.to_csv(os.path.join(a.out, "A_mri_only_auc.csv"), index=False)

    # Table B: paired difference CL vs original (same patients, same head)
    rows = []
    for name, *_ in SETS[1:]:
        for m in KEY:
            O, C = oofs["original"], oofs[name]; c = sorted(set(O.index) & set(C.index))
            y = y_of[c].values; po, pc = O.loc[c, m].values, C.loc[c, m].values
            md, lo, hi, pl = paired(y, pc, po)
            rows.append({"embedding set": name, "head": m, "n": len(c), "AUC original": roc_auc_score(y, po), "AUC contrastive": roc_auc_score(y, pc),
                         "difference": md, "diff CI": f"{lo:+.2f} to {hi:+.2f}", "P(diff<=0)": pl,
                         "prediction correlation (Spearman)": pd.Series(pc).corr(pd.Series(po), method="spearman")})
    B = pd.DataFrame(rows); B.to_csv(os.path.join(a.out, "B_contrastive_vs_original.csv"), index=False)

    # Table C: shared-space projection vectors as features (patient level)
    rows = []
    for name, d in [("CL-std", "mri_uni"), ("CL-s2sd", "mri_uni_s2sd"), ("CL-sup", "mri_uni_sup")]:
        oof = {}
        for k in range(5):
            P = pd.read_csv(os.path.join(a.root, d, f"mri_proj_patient_fold{k}.csv")); P = P[P.cid.isin(y_of.index)]
            Z = [c for c in P.columns if c.startswith("z") and c[1:].isdigit()]
            tr, te = P[P.split == "train"], P[P.split == "test"]
            inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
            m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=inner, scoring="roc_auc", max_iter=5000))
            m.fit(tr[Z].values, y_of[tr.cid].values); oof.update(dict(zip(te.cid, m.predict_proba(te[Z].values)[:, 1])))
        c = sorted(oof); y = y_of[c].values; p = np.array([oof[i] for i in c]); lo, hi = boot(y, p)
        rows.append({"embedding set": name, "features": f"{len(Z)}-d shared-space projection", "head": "LR_innerCV", "n": len(c),
                     "AUC": roc_auc_score(y, p), "CI": f"{lo:.2f}-{hi:.2f}", "perm p": perm(y, p)})
    C = pd.DataFrame(rows); C.to_csv(os.path.join(a.out, "C_projection_features_auc.csv"), index=False)

    # Table D: late fusion (mean of log-odds) with frozen pathology heads, patients with both modalities
    PH = pd.read_csv(os.path.join(a.root, "prediction_heads", "oof_all_heads.csv")); PH["cid"] = PH.case.map(to_cid)
    rows = []
    for enc, head in PATH:
        q = PH[(PH.encoder == enc) & (PH["head"] == head)].set_index("cid")
        for mri_head in ["max | LR_innerCV", "mean | LR_innerCV"]:
            base = None
            for name, *_ in SETS:
                O = oofs[name]; c = sorted(set(q.index) & set(O.index)); y = y_of[c].values
                pp, pm = q.loc[c, "prob"].values, O.loc[c, mri_head].values
                pf = 1 / (1 + np.exp(-(logit(pp) + logit(pm)) / 2)); lo, hi = boot(y, pf)
                r = {"pathology": f"{enc} {head}", "MRI head": mri_head, "MRI embeddings": name, "n": len(c),
                     "AUC pathology": roc_auc_score(y, pp), "AUC MRI": roc_auc_score(y, pm), "AUC fusion": roc_auc_score(y, pf),
                     "fusion CI": f"{lo:.2f}-{hi:.2f}", "fusion perm p": perm(y, pf)}
                if name == "original": base = pf
                else:
                    md, l2, h2, _ = paired(y, pf, base); r.update({"fusion vs original-MRI fusion": md, "diff CI": f"{l2:+.2f} to {h2:+.2f}"})
                rows.append(r)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(a.out, "D_late_fusion.csv"), index=False)

    # Table E: how far did the embeddings move? (same fold-model, same lesion, held-out patients)
    rows = []
    for name, d, pref in SETS[1:]:
        if pref == "t": continue
        cs, rs = [], []
        for k in range(5):
            O = pd.read_csv(os.path.join(a.root, "mri_embeddings", f"mri_emb_lesion_fold{k}.csv"))
            N = pd.read_csv(os.path.join(a.root, d, f"mri_emb_lesion_fold{k}.csv"))
            E = [f"e{j}" for j in range(32)]
            M = O.merge(N, on=["cid", "lesion_id"], suffixes=("_o", "_n")); M = M[M.split_o == "test"]
            Xo = M[[e + "_o" for e in E]].values; Xn = M[[e + "_n" for e in E]].values
            Xo_c, Xn_c = Xo - Xo.mean(0), Xn - Xn.mean(0)
            cs += list((Xo_c * Xn_c).sum(1) / (np.linalg.norm(Xo_c, axis=1) * np.linalg.norm(Xn_c, axis=1) + 1e-9))
            rs += [np.corrcoef(Xo[:, j], Xn[:, j])[0, 1] for j in range(32)]
        rows.append({"embedding set": name, "lesions compared (held-out)": len(cs),
                     "median per-lesion cosine to original (centred)": np.median(cs),
                     "median per-feature correlation to original": np.nanmedian(rs), "min per-feature correlation": np.nanmin(rs)})
    E_ = pd.DataFrame(rows); E_.to_csv(os.path.join(a.out, "E_embedding_drift.csv"), index=False)

    # Table F: contrastive training diagnostics (retrieval + segmentation)
    rows = []
    for name, d in [("CL-std", "mri_uni"), ("CL-s2sd", "mri_uni_s2sd"), ("CL-sup", "mri_uni_sup")]:
        R = pd.read_csv(os.path.join(a.root, d, "test_retrieval_summary.csv"))
        obs = (R.test_mean_rank * R.n_test).sum(); exp = (R.chance_mean_rank * R.n_test).sum(); n = R.n_test.sum()
        var = (R.n_test * (R.n_test ** 2 - 1) / 12).sum()          # uniform rank under no alignment
        z = (obs - exp) / np.sqrt(var)
        from math import erf, sqrt
        rows.append({"embedding set": name, "held-out patients": int(n), "pooled mean rank": obs / n, "chance mean rank": exp / n,
                     "z": z, "one-sided p (rank better than chance)": 0.5 * (1 + erf(z / sqrt(2))),
                     "top-1 (pooled)": (R.test_top1 * R.n_test).sum() / n, "best epochs": ",".join(map(str, R.best_epoch)),
                     "seg agreement original vs fine-tuned (mean)": R.dice_orig_vs_ft.mean(),
                     "seg agreement (min fold)": R.dice_orig_vs_ft.min()})
    F = pd.DataFrame(rows); F.to_csv(os.path.join(a.out, "F_training_diagnostics.csv"), index=False)

    # Table G: by study (MRI-only, key heads)
    rows = []
    for name, *_ in SETS:
        O = oofs[name]
        for m in ["mean | LR_innerCV", "max | LR_innerCV"]:
            for s in (13, 18):
                c = [i for i in O.index if irb_of[i] == s]; y = y_of[c].values
                rows.append({"embedding set": name, "head": m, "study": f"IRB{s}", "n": len(c),
                             "AUC": roc_auc_score(y, O.loc[c, m].values) if len(set(y)) == 2 else np.nan})
    G = pd.DataFrame(rows).pivot_table(index=["embedding set", "head"], columns="study", values="AUC").reset_index()
    G.to_csv(os.path.join(a.out, "G_by_study.csv"), index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for t, X in [("A", A), ("B", B), ("C", C), ("D", D), ("E", E_), ("F", F), ("G", G)]:
        print(f"\n=== {t}\n" + X.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
