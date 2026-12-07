"""Late fusion with v2 pathology on all patients with both modalities (n = 47), GG2 vs GG3+.

Inputs (all out-of-fold, same 5 folds):
  uni_v2/oof_predictions.csv, conch_v2/oof_predictions.csv    ABMIL v2 pathology (case, fold, target, prob)
  mri_patient_heads/oof_mri_heads.csv                          MRI heads; primary MRI head = "max | LR_innerCV"
Fusion:
  fixed 50/50 log-odds average (pre-specified main method), rank average, mean probability
  fitted weights = logistic stacking on the two log-odds, fit leave-one-fold-out (fold k is scored by a model fit
                   only on the other folds' out-of-fold scores)
Statistics: AUC with bootstrap 95% CI, label-permutation p (vs chance), paired DeLong test vs the fixed fusion and
            vs each single modality on the same patients.
Usage: python run_late_fusion_v2.py --root <embeddings folder> [--out <dir>]
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEED = 2026; EPS = 1e-4; rng = np.random.default_rng(SEED)
MRI_MODEL = "max | LR_innerCV"


def to_cid(c):
    return ("Prostate_irb13_" + c.split("-")[-1]) if c.startswith("13-0756-") else ("Prostate_irb18_" + c.split("-")[-1].zfill(3))
def logit(p): p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))
def rank01(x): return (pd.Series(x).rank().values - 1) / (len(x) - 1)


def delong_components(y, s):
    pos, neg = s[y == 1], s[y == 0]
    cmp = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :])
    return cmp.mean(1), cmp.mean(0), cmp.mean()            # V10 (per positive), V01 (per negative), AUC


def delong_paired(y, s1, s2):
    """Two-sided p for AUC(s1) - AUC(s2) on the same patients (DeLong et al. 1988)."""
    a10, a01, A1 = delong_components(y, s1); b10, b01, A2 = delong_components(y, s2)
    m, n = len(a10), len(a01)
    S10 = np.cov(np.vstack([a10, b10])); S01 = np.cov(np.vstack([a01, b01]))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / m + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / n
    d = A1 - A2
    if var <= 0: return d, np.nan, (np.nan, np.nan)
    se = np.sqrt(var); z = d / se
    return d, 2 * norm.sf(abs(z)), (d - 1.96 * se, d + 1.96 * se)


def boot_ci(y, s, n=2000):
    a = [roc_auc_score(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n)) if len(set(y[i])) == 2]
    return np.percentile(a, [2.5, 97.5])
def perm_p(y, s, n=2000):
    o = roc_auc_score(y, s); return (1 + sum(roc_auc_score(rng.permutation(y), s) >= o for _ in range(n))) / (n + 1)


def stack_lofo(d):
    """Fitted weights: logistic regression on [logit MRI, logit path], fold k scored by a fit on the other folds."""
    out = np.empty(len(d)); coefs = {}
    X = np.c_[logit(d.p_mri.values), logit(d.p_path.values)]; y = d.y.values
    for k in sorted(d.fold.unique()):
        te = (d.fold == k).values
        m = LogisticRegression(C=1.0).fit(X[~te], y[~te])
        out[te] = m.decision_function(X[te]); coefs[int(k)] = np.round(m.coef_[0], 3).tolist()
    return out, coefs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args(); out = a.out or os.path.join(a.root, "late_fusion_v2"); os.makedirs(out, exist_ok=True)
    M = pd.read_csv(os.path.join(a.root, "mri_patient_heads", "oof_mri_heads.csv"))[["cid", "y", "fold", MRI_MODEL]]
    M = M.rename(columns={MRI_MODEL: "p_mri", "fold": "fold_mri"})
    rows, oofs, coef_log = [], [], {}
    for enc in ["uni_v2", "conch_v2"]:
        P = pd.read_csv(os.path.join(a.root, enc, "oof_predictions.csv")).dropna(subset=["prob"])
        P["cid"] = P.case.astype(str).map(to_cid)
        d = P.rename(columns={"prob": "p_path"}).merge(M, on="cid", how="inner")
        assert (d.fold == d.fold_mri).all(), "pathology and MRI folds disagree"
        assert (d.target == d.y).all(), "labels disagree"
        y = d.y.values; pm, pp = d.p_mri.values, d.p_path.values
        stack, coefs = stack_lofo(d); coef_log[enc] = coefs
        S = {"MRI only": pm, "Pathology only": pp,
             "Fixed 50/50 log-odds (main)": (logit(pm) + logit(pp)) / 2,
             "Rank average": (rank01(pm) + rank01(pp)) / 2,
             "Mean probability": (pm + pp) / 2,
             "Fitted weights (LOFO stacking)": stack}
        ref = S["Fixed 50/50 log-odds (main)"]
        for name, s in S.items():
            lo, hi = boot_ci(y, s)
            r = {"pathology": enc, "model": name, "n": len(y), "n_GG3plus": int(y.sum()), "AUC": roc_auc_score(y, s),
                 "CI_low": lo, "CI_high": hi, "perm_p_vs_chance": perm_p(y, s)}
            if name != "Fixed 50/50 log-odds (main)":
                dd, p, (cl, ch) = delong_paired(y, s, ref)
                r.update({"dAUC_vs_fixed": dd, "dAUC_CI_low": cl, "dAUC_CI_high": ch, "DeLong_p_vs_fixed": p})
            rows.append(r)
            oofs.append(pd.DataFrame({"cid": d.cid, "fold": d.fold, "y": y, "pathology": enc, "model": name, "score": s}))
        for single in ["MRI only", "Pathology only"]:
            dd, p, (cl, ch) = delong_paired(y, ref, S[single])
            rows.append({"pathology": enc, "model": f"Fixed fusion gain over {single}", "n": len(y), "n_GG3plus": int(y.sum()),
                         "AUC": np.nan, "dAUC_vs_fixed": dd, "dAUC_CI_low": cl, "dAUC_CI_high": ch, "DeLong_p_vs_fixed": p})
        rows.append({"pathology": enc, "model": "Score correlation (Spearman, MRI vs pathology)", "n": len(y),
                     "AUC": pd.Series(pm).corr(pd.Series(pp), method="spearman")})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(out, "fusion_v2_results.csv"), index=False)
    pd.concat(oofs).to_csv(os.path.join(out, "oof_fusion_v2.csv"), index=False)
    pd.Series({k: str(v) for k, v in coef_log.items()}).to_csv(os.path.join(out, "fitted_weights_per_fold.csv"),
                                                              header=["coef_[logitMRI, logitPath]_per_fold"])
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(R.round(3).to_string(index=False))
    print("\nFitted-weight coefficients per held-out fold [MRI, pathology]:", coef_log)


if __name__ == "__main__":
    main()
