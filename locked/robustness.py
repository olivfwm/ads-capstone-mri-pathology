#!/usr/bin/env python
"""
Locked fusion result plus robustness checks, from predictions.csv (build_predictions.py).

Usage:
  python robustness.py predictions.csv --mri mri__nnunet_maxpool_lr --path path__uni_abmil_v2 --out results/

Analyses (all on out-of-fold probabilities; nothing is refitted):
  1. Locked pipeline: fusion = mean of log-odds (probabilities clipped to [1e-4, 1 - 1e-4]).
     AUC of MRI, pathology and fusion on patients with both; DeLong CIs and tests;
     paired bootstrap of the AUC differences.
  2. Selection-corrected permutation test: the best AUC over every MRI x pathology column pair
     under five fusion rules, compared with the same maximum under shuffled labels.
  3. Leave-one-patient-out: how much any single patient moves each AUC and the fusion gain.
  4. AUC by source study (IRB13 vs IRB18) with a logistic interaction test.
  5. Patients missing pathology: who they are, and "fusion if pathology, else MRI" on everyone with MRI.
  6. Precision now vs at about 200 patients.

Outputs in --out: report.md, summary.json, selection_grid.csv, permutation_null.csv, lopo.csv,
by_study.csv, roc_locked.png, permutation_null.png
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-4
RULES = ["mean_logodds", "mean_prob", "mean_rank", "max_prob", "min_prob"]


# ----------------------------------------------------------------------------- basics
def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fuse(pm, pp, rule="mean_logodds"):
    pm, pp = np.asarray(pm, float), np.asarray(pp, float)
    if rule == "mean_logodds":
        return (logit(pm) + logit(pp)) / 2
    if rule == "mean_prob":
        return (pm + pp) / 2
    if rule == "mean_rank":
        return (stats.rankdata(pm) + stats.rankdata(pp)) / 2
    if rule == "max_prob":
        return np.maximum(pm, pp)
    if rule == "min_prob":
        return np.minimum(pm, pp)
    raise ValueError(rule)


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def delong(y, scores):
    """DeLong (1988): AUCs and their covariance for several scores on the same patients."""
    y = np.asarray(y)
    S = np.atleast_2d(np.asarray(scores, float))
    pos, neg = S[:, y == 1], S[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    V10 = np.empty((S.shape[0], m))
    V01 = np.empty((S.shape[0], n))
    for i in range(S.shape[0]):
        c = (pos[i][:, None] > neg[i][None, :]) + 0.5 * (pos[i][:, None] == neg[i][None, :])
        V10[i], V01[i] = c.mean(1), c.mean(0)
    aucs = V10.mean(1)
    cov = np.atleast_2d(np.cov(V10)) / m + np.atleast_2d(np.cov(V01)) / n
    return aucs, cov


def delong_ci(y, s):
    a, cov = delong(y, s)
    se = float(np.sqrt(cov[0, 0]))
    return float(a[0]), se, max(0.0, a[0] - 1.96 * se), min(1.0, a[0] + 1.96 * se)


def delong_test(y, s1, s2):
    a, cov = delong(y, [s1, s2])
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(a[0] - a[1]), np.nan
    z = (a[0] - a[1]) / np.sqrt(var)
    return float(a[0] - a[1]), float(2 * stats.norm.sf(abs(z)))


def boot_diff(y, s1, s2, rng, n_boot):
    """Paired, label-stratified bootstrap of AUC(s1) - AUC(s2)."""
    y = np.asarray(y)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        d[b] = auc(y[idx], s1[idx]) - auc(y[idx], s2[idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return float(lo), float(hi), float(p)


def logistic_ll(X, y, iters=100):
    """Unpenalised logistic regression by Newton steps; returns (log-likelihood, converged)."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    eta = np.clip(X @ beta, -30, 30)
    ll = float(np.sum(y * eta - np.log1p(np.exp(eta))))
    return ll, bool(np.max(np.abs(beta)) < 15)


def fmt(x, d=3):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


# ----------------------------------------------------------------------------- analyses
def locked(df, mri, path, rng, n_boot):
    y = df["label"].values
    sm, sp = df[mri].values.astype(float), df[path].values.astype(float)  # unclipped
    sf = fuse(df[mri], df[path])
    res = {"n": int(len(df)), "n_pos": int(y.sum())}
    for name, s in (("mri", sm), ("pathology", sp), ("fusion", sf)):
        a, se, lo, hi = delong_ci(y, s)
        res[name] = {"auc": a, "se": se, "ci95": [lo, hi]}
    for other, s in (("mri", sm), ("pathology", sp)):
        diff, p = delong_test(y, sf, s)
        lo, hi, pb = boot_diff(y, sf, s, rng, n_boot)
        res[f"fusion_minus_{other}"] = {"diff": diff, "delong_p": p, "boot_ci95": [lo, hi], "boot_p": pb}
    return res, (y, sm, sp, sf)


def selection_test(full, mri_cols, path_cols, locked_pair, rng, n_perm, include_single):
    """Max AUC over all candidate scores, observed vs label-shuffled."""
    y_all = full["label"].values
    n = len(full)
    names, R, M = [], [], []

    def add(name, score, mask):
        r = np.zeros(n)
        r[mask] = stats.rankdata(score)
        names.append(name)
        R.append(r)
        M.append(mask.astype(float))

    for cm in mri_cols:
        for cp in path_cols:
            mask = (full[cm].notna() & full[cp].notna()).values
            if mask.sum() < 10:
                continue
            for rule in RULES:
                add((cm, cp, rule), fuse(full.loc[mask, cm], full.loc[mask, cp], rule), mask)
    if include_single:
        for c in mri_cols + path_cols:
            mask = full[c].notna().values
            add((c, "", "single"), full.loc[mask, c].values, mask)
    R, M = np.array(R).T, np.array(M).T  # n x C

    def aucs(Y):  # Y: P x n
        n1 = Y @ M
        n0 = M.sum(0)[None, :] - n1
        with np.errstate(invalid="ignore", divide="ignore"):
            return (Y @ R - n1 * (n1 + 1) / 2) / (n1 * n0)

    obs = aucs(y_all[None, :].astype(float))[0]
    Y = np.array([rng.permutation(y_all) for _ in range(n_perm)], float)
    null = aucs(Y)
    null_max = np.nanmax(null, axis=1)
    li = names.index((*locked_pair, "mean_logodds"))
    best = int(np.nanargmax(obs))
    grid = pd.DataFrame([{"mri": a, "pathology": b, "rule": r, "auc": v, "n": int(M[:, i].sum())}
                         for i, ((a, b, r), v) in enumerate(zip(names, obs))]).sort_values("auc", ascending=False)
    res = {
        "n_candidates": len(names),
        "n_mri_models": len(mri_cols), "n_path_models": len(path_cols),
        "include_single_models": include_single,
        "best": {"mri": names[best][0], "pathology": names[best][1], "rule": names[best][2], "auc": float(obs[best])},
        "locked_auc": float(obs[li]),
        "p_best_selection_corrected": float((1 + (null_max >= obs[best]).sum()) / (1 + n_perm)),
        "p_locked_selection_corrected": float((1 + (null_max >= obs[li]).sum()) / (1 + n_perm)),
        "p_locked_uncorrected": float((1 + (null[:, li] >= obs[li]).sum()) / (1 + n_perm)),
        "null_max_95th": float(np.percentile(null_max, 95)),
        "locked_rank_among_candidates": int((obs > obs[li]).sum() + 1),
    }
    return res, grid, pd.DataFrame({"null_max_auc": null_max, "null_locked_auc": null[:, li]})


def lopo(df, mri, path):
    y = df["label"].values
    sm, sp = df[mri].values.astype(float), df[path].values.astype(float)  # unclipped
    sf = fuse(df[mri], df[path])
    base = {"mri": auc(y, sm), "pathology": auc(y, sp), "fusion": auc(y, sf)}
    rows = []
    for i in range(len(df)):
        k = np.arange(len(df)) != i
        r = {"patient": df["path_folder"].iloc[i], "label": int(y[i]),
             "mri": auc(y[k], sm[k]), "pathology": auc(y[k], sp[k]), "fusion": auc(y[k], sf[k])}
        r["gain_vs_mri"] = r["fusion"] - r["mri"]
        r["gain_vs_path"] = r["fusion"] - r["pathology"]
        rows.append(r)
    t = pd.DataFrame(rows)
    g_m, g_p = base["fusion"] - base["mri"], base["fusion"] - base["pathology"]
    t["influence_on_gain_vs_mri"] = t["gain_vs_mri"] - g_m
    t = t.sort_values("influence_on_gain_vs_mri", key=np.abs, ascending=False)
    res = {k: {"full": base[k], "min": float(t[k].min()), "max": float(t[k].max())} for k in base}
    for k, g in (("gain_vs_mri", g_m), ("gain_vs_path", g_p)):
        res[k] = {"full": g, "min": float(t[k].min()), "max": float(t[k].max()),
                  "sign_flips": int((np.sign(t[k]) != np.sign(g)).sum()) if g != 0 else None}
    res["most_influential"] = t.head(3)[["patient", "label", "influence_on_gain_vs_mri"]].to_dict("records")
    return res, t


def by_study(df, mri, path):
    y = df["label"].values
    st = df["study"].astype(str).values
    levels = sorted(set(st))
    scores = {"mri": df[mri].values.astype(float), "pathology": df[path].values.astype(float),
              "fusion": fuse(df[mri], df[path])}
    rows, inter = [], {}
    for name, s in scores.items():
        for lv in levels:
            k = st == lv
            yk = y[k]
            if yk.min() == yk.max():
                rows.append({"score": name, "study": lv, "n": int(k.sum()), "n_pos": int(yk.sum()),
                             "auc": np.nan, "ci_lo": np.nan, "ci_hi": np.nan})
                continue
            a, se, lo, hi = delong_ci(yk, s[k])
            rows.append({"score": name, "study": lv, "n": int(k.sum()), "n_pos": int(yk.sum()),
                         "auc": a, "ci_lo": lo, "ci_hi": hi})
        if len(levels) == 2:
            r = stats.rankdata(s)  # rank scale: matches AUC, unaffected by extreme probabilities
            z = (r - r.mean()) / (r.std() or 1)
            g = (st == levels[1]).astype(float)
            X0 = np.column_stack([np.ones_like(z), z, g])
            X1 = np.column_stack([X0, z * g])
            ll0, ok0 = logistic_ll(X0, y)
            ll1, ok1 = logistic_ll(X1, y)
            lr = max(0.0, 2 * (ll1 - ll0))
            inter[name] = {"lr_stat": lr, "p": float(stats.chi2.sf(lr, 1)),
                           "note": "" if ok0 and ok1 else "near separation: p unreliable"}
    return pd.DataFrame(rows), inter


def missing_path(full, mri, path):
    have_m = full[mri].notna()
    have_p = full[path].notna()
    miss = full[have_m & ~have_p]
    res = {"n_mri": int(have_m.sum()), "n_path": int(have_p.sum()), "n_both": int((have_m & have_p).sum()),
           "missing_pathology": miss[["path_folder", "label", "study"]].to_dict("records"),
           "missing_mri": full[~have_m & have_p][["path_folder", "label", "study"]].to_dict("records")}
    sub = full[have_m]
    y = sub["label"].values
    sm = sub[mri].values.astype(float)  # unclipped, for MRI-alone AUC
    combo = np.where(sub[path].notna(), fuse(sub[mri], sub[path].fillna(0.5)), logit(sub[mri]))
    res["mri_auc_all_mri"] = delong_ci(y, sm)[0]
    res["mri_auc_both_only"] = auc(full.loc[have_m & have_p, "label"], full.loc[have_m & have_p, mri].values)
    a, se, lo, hi = delong_ci(y, combo)
    diff, p = delong_test(y, combo, sm)
    res["fusion_else_mri"] = {"n": int(len(sub)), "auc": a, "ci95": [lo, hi], "minus_mri": diff, "delong_p": p}
    return res


def precision(locked_res, target_n):
    n = locked_res["n"]
    f = np.sqrt(n / target_n)
    out = {"n_now": n, "n_target": target_n}
    for k in ("mri", "pathology", "fusion"):
        hw = 1.96 * locked_res[k]["se"]
        out[k] = {"ci_half_width_now": hw, "ci_half_width_at_target": hw * f}
    for k in ("fusion_minus_mri", "fusion_minus_pathology"):
        lo, hi = locked_res[k]["boot_ci95"]
        hw = (hi - lo) / 2
        out[k] = {"ci_half_width_now": hw, "ci_half_width_at_target": hw * f}
    out["assumption"] = "same prevalence and case mix; half-width scales with 1/sqrt(n)"
    return out


# ----------------------------------------------------------------------------- plots
def plots(out, arrays, null, sel):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    y, sm, sp, sf = arrays

    def roc(y, s):
        o = np.argsort(-s)
        ys = y[o]
        tpr = np.concatenate([[0], np.cumsum(ys) / ys.sum()])
        fpr = np.concatenate([[0], np.cumsum(1 - ys) / (1 - ys).sum()])
        return fpr, tpr

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for s, name in ((sm, "MRI"), (sp, "Pathology"), (sf, "Fusion")):
        fpr, tpr = roc(y, s)
        ax.plot(fpr, tpr, lw=2 if name == "Fusion" else 1.2, label=f"{name} (AUC {auc(y, s):.2f})")
    ax.plot([0, 1], [0, 1], ls=":", c="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"Out-of-fold ROC, n = {len(y)}")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "roc_locked.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.hist(null["null_max_auc"], bins=40, color="#9aa5b1")
    ax.axvline(sel["locked_auc"], c="#1f6feb", lw=2, label=f"Locked fusion {sel['locked_auc']:.2f}")
    ax.axvline(sel["best"]["auc"], c="#d1242f", lw=1.5, ls="--", label=f"Best of all {sel['best']['auc']:.2f}")
    ax.set(xlabel=f"Best AUC over {sel['n_candidates']} candidates, shuffled labels", ylabel="Shuffles")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "permutation_null.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- report
def report(S):
    L, sel, lp, ms, pr = S["locked"], S["selection"], S["lopo"], S["missing"], S["precision"]
    ci = lambda d: f"{fmt(d['auc'])} [{fmt(d['ci95'][0])}, {fmt(d['ci95'][1])}]"
    lines = [
        "# Robustness report", "",
        f"MRI: `{S['mri']}` | Pathology: `{S['path']}` | seed {S['seed']}", "",
        "Single-modality AUCs use the unclipped probabilities; clipping to [1e-4, 1 - 1e-4] applies only inside the fusion rule.", "",
        f"## 1. Locked pipeline (n = {L['n']}, {L['n_pos']} positive)", "",
        "| Score | AUC [95% CI, DeLong] |", "|---|---|",
        f"| MRI | {ci(L['mri'])} |", f"| Pathology | {ci(L['pathology'])} |", f"| Fusion | {ci(L['fusion'])} |", "",
        "| Comparison | Difference | Bootstrap 95% CI | DeLong p | Bootstrap p |", "|---|---|---|---|---|",
    ]
    for k, lab in (("fusion_minus_mri", "Fusion minus MRI"), ("fusion_minus_pathology", "Fusion minus pathology")):
        d = L[k]
        lines.append(f"| {lab} | {fmt(d['diff'])} | [{fmt(d['boot_ci95'][0])}, {fmt(d['boot_ci95'][1])}] "
                     f"| {fmt(d['delong_p'])} | {fmt(d['boot_p'])} |")
    lines += [
        "", "## 2. Selection-corrected permutation test", "",
        f"{sel['n_candidates']} candidates ({sel['n_mri_models']} MRI x {sel['n_path_models']} pathology models x "
        f"{len(RULES)} rules{', plus single models' if sel['include_single_models'] else ''}), {S['n_perm']} shuffles.", "",
        f"* Locked fusion AUC {fmt(sel['locked_auc'])}, rank {sel['locked_rank_among_candidates']} of {sel['n_candidates']}.",
        f"* Best candidate AUC {fmt(sel['best']['auc'])} ({sel['best']['mri']} + {sel['best']['pathology']}, {sel['best']['rule']}).",
        f"* 95th percentile of the best AUC under shuffled labels: {fmt(sel['null_max_95th'])}.",
        f"* p (locked, uncorrected) = {fmt(sel['p_locked_uncorrected'])}; p (locked, against the best-of-all null) = "
        f"{fmt(sel['p_locked_selection_corrected'])}; p (best candidate, corrected) = {fmt(sel['p_best_selection_corrected'])}.",
        "", "## 3. Leave-one-patient-out", "",
        "| | Full | Min | Max |", "|---|---|---|---|",
    ]
    for k in ("mri", "pathology", "fusion", "gain_vs_mri", "gain_vs_path"):
        lines.append(f"| {k} | {fmt(lp[k]['full'])} | {fmt(lp[k]['min'])} | {fmt(lp[k]['max'])} |")
    lines += ["", f"Removing one patient flips the sign of the gain over MRI in {lp['gain_vs_mri']['sign_flips']} case(s) "
              f"and over pathology in {lp['gain_vs_path']['sign_flips']} case(s).",
              "Most influential: " + "; ".join(f"{r['patient']} (label {r['label']}, {r['influence_on_gain_vs_mri']:+.3f})"
                                              for r in lp["most_influential"]),
              "", "## 4. By source study", "", "| Score | Study | n | Positive | AUC [95% CI] |", "|---|---|---|---|---|"]
    for r in S["by_study"]:
        lines.append(f"| {r['score']} | {r['study']} | {r['n']} | {r['n_pos']} | {fmt(r['auc'])} "
                     f"[{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}] |")
    for k, v in S["interaction"].items():
        lines.append(f"\nInteraction (score x study), {k}: LR {fmt(v['lr_stat'], 2)}, p = {fmt(v['p'])} {v['note']}")
    fe = ms["fusion_else_mri"]
    lines += ["", "## 5. Patients missing a modality", "",
              f"MRI {ms['n_mri']} | pathology {ms['n_path']} | both {ms['n_both']}.",
              "Missing pathology: " + (", ".join(f"{r['path_folder']} (label {r['label']})" for r in ms["missing_pathology"]) or "none"),
              "Missing MRI: " + (", ".join(f"{r['path_folder']} (label {r['label']})" for r in ms["missing_mri"]) or "none"),
              f"MRI AUC on all MRI patients {fmt(ms['mri_auc_all_mri'])} vs on patients with both {fmt(ms['mri_auc_both_only'])}.",
              f"Fusion if pathology, else MRI (n = {fe['n']}): AUC {fmt(fe['auc'])} [{fmt(fe['ci95'][0])}, {fmt(fe['ci95'][1])}], "
              f"minus MRI {fmt(fe['minus_mri'])}, DeLong p = {fmt(fe['delong_p'])}.",
              "", f"## 6. Precision now vs n = {pr['n_target']}", "",
              "| | 95% CI half-width now | At target n |", "|---|---|---|"]
    for k in ("mri", "pathology", "fusion", "fusion_minus_mri", "fusion_minus_pathology"):
        lines.append(f"| {k} | ±{fmt(pr[k]['ci_half_width_now'])} | ±{fmt(pr[k]['ci_half_width_at_target'])} |")
    lines += ["", f"Assumption: {pr['assumption']}."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--mri", required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--target-n", type=int, default=200)
    ap.add_argument("--include-single", action="store_true",
                    help="also count single models as candidates in the selection test (stricter)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    full = pd.read_csv(a.predictions)
    for c in (a.mri, a.path):
        if c not in full.columns:
            raise SystemExit(f"Column {c} not in {a.predictions}")
    mri_cols = [c for c in full.columns if c.startswith("mri__")]
    path_cols = [c for c in full.columns if c.startswith("path__")]
    both = full[full[a.mri].notna() & full[a.path].notna()].reset_index(drop=True)
    print(f"Patients: {len(full)} | MRI {full[a.mri].notna().sum()} | pathology {full[a.path].notna().sum()} "
          f"| both {len(both)} ({int(both['label'].sum())} positive)")

    S = {"mri": a.mri, "path": a.path, "seed": a.seed, "n_perm": a.n_perm, "n_boot": a.n_boot}
    print("1/6 locked pipeline")
    S["locked"], arrays = locked(both, a.mri, a.path, rng, a.n_boot)
    print("2/6 selection-corrected permutation test")
    S["selection"], grid, null = selection_test(full, mri_cols, path_cols, (a.mri, a.path), rng,
                                                a.n_perm, a.include_single)
    grid.to_csv(os.path.join(a.out, "selection_grid.csv"), index=False)
    null.to_csv(os.path.join(a.out, "permutation_null.csv"), index=False)
    print("3/6 leave-one-patient-out")
    S["lopo"], lt = lopo(both, a.mri, a.path)
    lt.to_csv(os.path.join(a.out, "lopo.csv"), index=False)
    print("4/6 by source study")
    bs, S["interaction"] = by_study(both, a.mri, a.path)
    bs.to_csv(os.path.join(a.out, "by_study.csv"), index=False)
    S["by_study"] = bs.to_dict("records")
    print("5/6 missing modalities")
    S["missing"] = missing_path(full, a.mri, a.path)
    print("6/6 precision")
    S["precision"] = precision(S["locked"], a.target_n)

    plots(a.out, arrays, null, S["selection"])
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(S, f, indent=2, default=lambda o: None if isinstance(o, float) and np.isnan(o) else str(o))
    rep = report(S)
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write(rep)
    print("\n" + rep)
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
