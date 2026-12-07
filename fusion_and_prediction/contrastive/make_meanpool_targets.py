"""Build label-free pathology targets for contrastive training, plus a CPU go/no-go check.

Pathology version: v2 only (UNI v2 / CONCH v2). Patients and fold splits are copied from uni_v2/emb_fold{k}.npz.

Why: the ABMIL patient embeddings (uni_v2/emb_fold{k}.npz) were trained on the GG3+ label. On training patients
they separate the label perfectly and form two tight clusters (cosine ~0.9 within a label, ~0.4 across), so
InfoNCE sees almost no patient-specific signal. Mean-pooling the frozen UNI/CONCH tile features never sees a
label, so the target keeps each patient's own morphology.

Output: <out>/emb_fold{k}.npz in the SAME format as uni_v2/emb_fold{k}.npz (cases, emb, split, label, prob),
with the same patients and train/test split per fold, so training only needs --path-dir <out>.
Optional --pca K: per fold, fit PCA on that fold's TRAIN patients only and keep K components.

Go/no-go check (printed, and saved to <out>/check.csv), per fold, for BOTH the existing ABMIL v2 targets and the
new mean-pooled targets, so the two can be compared directly:
  * train label separability (should be well below the 1.00 of the ABMIL targets)
  * linear CCA between frozen MRI patient vectors and the new targets: held-out canonical correlation and
    retrieval mean rank vs chance. If retrieval is still at chance here, fine-tuning is unlikely to fix it.

Usage (CPU is fine):
  python make_meanpool_targets.py --pooled ../frozen_pathology/pooled_conch.npz --ref-dir ../conch_v2 \
      --out ../conch_v2_meanpool_pca16 --pca 16                     (seconds; from pool_tile_features.py output)
  python make_meanpool_targets.py --feat-dir <UNI v2 tile-feature folder> --ref-dir ../uni_v2 --out ../uni_v2_meanpool
  python make_meanpool_targets.py ... --pca 16 --out ../uni_v2_meanpool_pca16
  (CONCH v2: --feat-dir <CONCH v2 tile-feature folder> --ref-dir ../conch_v2 --out ../conch_v2_meanpool_pca16)
"""
import argparse, os, re, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def load_tiles(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".h5", ".hdf5"):
        import h5py
        with h5py.File(path, "r") as f:
            for key in ("features", "feats", "embeddings", "x"):
                if key in f:
                    return np.asarray(f[key], np.float32)
            raise KeyError(f"{path}: no features dataset, keys = {list(f.keys())}")
    if ext == ".pt":
        import torch
        x = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(x, dict):
            x = next(x[k] for k in ("features", "feats", "embeddings", "x") if k in x)
        return np.asarray(x.float().numpy() if hasattr(x, "float") else x, np.float32)
    if ext == ".npy":
        return np.load(path).astype(np.float32)
    if ext == ".npz":
        z = np.load(path); return np.asarray(z[z.files[0]], np.float32)
    raise ValueError(path)


def files_for(feat_dir, case):
    """All tile-feature files for one patient: a folder named <case>, or files named <case>[_-.]... anywhere below."""
    exts = (".h5", ".hdf5", ".pt", ".npy", ".npz")
    d = [p for p in glob.glob(os.path.join(feat_dir, "**", case), recursive=True) if os.path.isdir(p)]
    if d:
        return sorted(p for p in glob.glob(os.path.join(d[0], "**", "*"), recursive=True) if p.lower().endswith(exts))
    pat = re.compile(rf"^{re.escape(case)}(?![0-9])")
    return sorted(p for p in glob.glob(os.path.join(feat_dir, "**", "*"), recursive=True)
                  if p.lower().endswith(exts) and pat.match(os.path.basename(p)))


def mri_vectors(mri_dir, k, cid_of_case):
    f = os.path.join(mri_dir, f"mri_emb_lesion_fold{k}.csv")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f); cols = [c for c in d.columns if c.startswith("e") and c[1:].isdigit()]
    return d.groupby("cid")[cols].max()          # max over lesions, as in the best MRI head


def check_fold(emb, cases, split, label, M, cid_of_case, pca_dims=4):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cross_decomposition import CCA
    tr, te = split == "train", split == "test"
    r = {}
    p = cross_val_predict(LogisticRegression(C=0.1, max_iter=5000), StandardScaler().fit_transform(emb[tr]), label[tr],
                          cv=StratifiedKFold(4, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    r["train_label_sep_auc"] = roc_auc_score(label[tr], p)
    Xn = emb / np.linalg.norm(emb, axis=1, keepdims=True); S = Xn @ Xn.T
    same = label[:, None] == label[None, :]; off = ~np.eye(len(label), dtype=bool)
    m = np.outer(tr, tr)
    r["train_cos_same"], r["train_cos_diff"] = S[m & same & off].mean(), S[m & ~same].mean()
    if M is not None:
        cid = np.array([cid_of_case.get(c) for c in cases])
        ok = np.array([c in M.index for c in cid])
        a, b = tr & ok, te & ok
        if b.sum() >= 3:
            sx = StandardScaler().fit(M.loc[cid[a]].values); sy = StandardScaler().fit(emb[a])
            px = PCA(pca_dims).fit(sx.transform(M.loc[cid[a]])); py = PCA(pca_dims).fit(sy.transform(emb[a]))
            fx = lambda X: px.transform(sx.transform(X)); fy = lambda Y: py.transform(sy.transform(Y))
            cca = CCA(1).fit(fx(M.loc[cid[a]].values), fy(emb[a]))
            u, v = cca.transform(fx(M.loc[cid[b]].values), fy(emb[b]))
            u, v = u.ravel(), v.ravel()
            r["heldout_canon_r"] = np.corrcoef(u, v)[0, 1]
            D = -np.abs(u[:, None] - v[None, :])
            r["heldout_mean_rank"] = np.mean([(D[i] > D[i, i]).sum() + 1 for i in range(len(u))])
            r["chance_mean_rank"] = (b.sum() + 1) / 2
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default=None, help="folder with per-slide tile features (.h5 / .pt / .npy)")
    ap.add_argument("--pooled", default=None, help="pooled_<enc>.npz from frozen_pathology/pool_tile_features.py "
                                                   "(per-patient tile summaries); used instead of --feat-dir")
    ap.add_argument("--stat", choices=["mean", "meanstd"], default="mean",
                    help="with --pooled: per-patient tile mean, or [mean, std across tiles]")
    ap.add_argument("--ref-dir", default=os.path.join(ROOT, "uni_v2"), help="v2 ABMIL emb_fold{k}.npz: patients + fold splits")
    ap.add_argument("--table", default=os.path.join(ROOT, "patients.csv"))
    ap.add_argument("--mri-emb-dir", default=os.path.join(ROOT, "mri_embeddings"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--pca", type=int, default=0, help="keep K PCA components fitted on each fold's train patients (0 = off)")
    ap.add_argument("--max-tiles", type=int, default=0, help="random subset of tiles per slide (0 = all)")
    a = ap.parse_args()
    if bool(a.feat_dir) == bool(a.pooled):
        raise SystemExit("give exactly one of --feat-dir or --pooled")
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)

    T = pd.read_csv(a.table)
    T["cid"] = [f"Prostate_irb13_{int(c)}" if int(i) == 13 else f"Prostate_irb18_{int(c):03d}" for i, c in zip(T.irb, T.case)]
    cid_of_case = dict(zip(T.path_folder.astype(str), T.cid))

    if not os.path.isdir(a.ref_dir):
        raise SystemExit(f"--ref-dir not found: {a.ref_dir} (expected the v2 pathology folder, e.g. ../uni_v2)")
    if re.search(r"v1\b|v1$", os.path.basename(os.path.normpath(a.ref_dir))):
        print(f"WARNING: --ref-dir {a.ref_dir} looks like v1; the project uses v2 only")
    lab_of = dict(zip(T.path_folder.astype(str), T.target_gg3plus))
    ref = {}
    for k in range(5):
        z = np.load(os.path.join(a.ref_dir, f"emb_fold{k}.npz"))
        cs = np.array([str(c) for c in z["cases"]])
        ref[k] = dict(cases=cs, emb=np.asarray(z["emb"], np.float32), split=np.asarray(z["split"]).astype(str),
                      label=np.asarray(z["label"]) if "label" in z.files else np.array([lab_of.get(c, -1) for c in cs]),
                      prob=np.asarray(z["prob"], float) if "prob" in z.files else np.full(len(cs), np.nan))
    cases = sorted({str(c) for z in ref.values() for c in z["cases"]})
    pooled, missing = {}, []
    if a.pooled:
        zp = np.load(a.pooled)
        V = zp["mean"] if a.stat == "mean" else np.hstack([zp["mean"], zp["std"]])
        have = {str(c): v.astype(np.float32) for c, v in zip(zp["cases"], V)}
        for c in cases:
            (pooled.__setitem__(c, have[c]) if c in have else missing.append(c))
        print(f"pooled file {a.pooled}: {len(have)} patients, {a.stat}, dim {V.shape[1]}")
    for c in ([] if a.pooled else cases):
        fs = files_for(a.feat_dir, c)
        if not fs:
            missing.append(c); continue
        X = np.concatenate([load_tiles(f) for f in fs])
        if a.max_tiles and len(X) > a.max_tiles:
            X = X[rng.choice(len(X), a.max_tiles, replace=False)]
        pooled[c] = X.mean(0)
        print(f"{c}: {len(fs)} file(s), {len(X)} tiles, dim {X.shape[1]}")
    if missing:
        print(f"WARNING: no tile features found for {len(missing)} patient(s): {missing}")
    if not pooled:
        raise SystemExit(f"No tile features found ({a.pooled or a.feat_dir}): check the path and patient names")

    rows = []
    for k, z in ref.items():
        keep = np.array([str(c) in pooled for c in z["cases"]])
        cs = np.array([str(c) for c in z["cases"]])[keep]
        emb = np.stack([pooled[c] for c in cs]).astype(np.float32)
        split, label, prob = z["split"][keep], z["label"][keep], z["prob"][keep]
        if a.pca:
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler
            tr = split == "train"
            sc = StandardScaler().fit(emb[tr]); pc = PCA(a.pca, random_state=0).fit(sc.transform(emb[tr]))
            emb = pc.transform(sc.transform(emb)).astype(np.float32)
        np.savez(os.path.join(a.out, f"emb_fold{k}.npz"), cases=cs, emb=emb, split=split, label=label, prob=prob)
        r = {"fold": k, "n_train": int((split == "train").sum()), "n_test": int((split == "test").sum()), "dim": emb.shape[1]}
        M = mri_vectors(a.mri_emb_dir, k, cid_of_case)
        r.update(check_fold(emb, cs, split, label, M, cid_of_case))
        rr = check_fold(z["emb"][keep], cs, split, label, M, cid_of_case)       # same patients, ABMIL v2 target
        r.update({"abmil_" + key: v for key, v in rr.items()})
        rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, "check.csv"), index=False)
    pd.set_option("display.width", 200); print(R.round(3).to_string(index=False))
    w = R.n_test / R.n_test.sum()
    print("\n                        mean-pooled (new)   ABMIL v2 (current)")
    print(f"train label separability    {R.train_label_sep_auc.mean():6.2f}            {R.abmil_train_label_sep_auc.mean():6.2f}"
          "   (near 1.00 = target is just the label)")
    print(f"train cosine same/diff  {R.train_cos_same.mean():5.2f}/{R.train_cos_diff.mean():.2f}       "
          f"{R.abmil_train_cos_same.mean():5.2f}/{R.abmil_train_cos_diff.mean():.2f}")
    if "heldout_mean_rank" in R:
        print(f"held-out canonical r        {(R.heldout_canon_r * w).sum():6.2f}            {(R.abmil_heldout_canon_r * w).sum():6.2f}")
        print(f"held-out retrieval rank     {(R.heldout_mean_rank * w).sum():6.2f}            {(R.abmil_heldout_mean_rank * w).sum():6.2f}"
              f"   (chance {(R.chance_mean_rank * w).sum():.2f}; lower is better)")
        print("Go: the new targets' rank is clearly below chance (and below ABMIL). No-go: still about at chance.")
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
