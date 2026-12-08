#!/usr/bin/env python
"""
Contrastive shared space on frozen embeddings, then linear probes (Olivia, 2026-12-02).

Idea (CLIP-style alignment scaled to a small cohort, read out with linear probes as in
LSM-2, SensorFM and the OpenMHC benchmark):
  * Both encoders stay frozen. MRI: Mahima's nnU-Net lesion embeddings (32 dims, fold k uses
    nnU-Net model k). Pathology: UNI tile features (1024 dims), which never saw a label.
  * Only two small linear projections are learned, one per modality, into a shared 8-dim
    space, with a symmetric contrastive (InfoNCE) loss: a patient's MRI and pathology are
    pulled together and other patients are pushed apart. No grade labels are used here.
  * Many training pairs per patient come from random views: a random 25% of the patient's
    tiles (averaged), and random lesion dropout (max-pooled).
  * The learned space is then read out with logistic regression (a linear probe).

Everything below was fixed before any result was seen. This is a secondary analysis; it
cannot change the locked result.

  Patients   usable, both modalities, same five folds as the locked pipeline (patients.csv)
  MRI        lesion embeddings standardized on training lesions; view = lesion dropout 0.3
             (at least one kept) then max-pool; evaluation = max-pool of all lesions
  Pathology  up to 4,000 tiles per patient, sampled once (seed); StandardScaler + PCA(16)
             fit on training patients' mean tile features; view = mean of a random 25% of
             tiles; evaluation = mean of all sampled tiles
  Heads      linear, no bias, 32 -> 8 and 16 -> 8, L2-normalized; temperature 0.1;
             Adam lr 0.01, weight decay 0.001; 500 steps, all training patients per step
  Seeds      5 (20261202 + s); probe probabilities and similarity matrices are averaged
             over seeds (embeddings are not averaged, since each seed's space is rotated)
  Probes     LogisticRegression(C=1.0) on the shared embeddings, fit on training patients

Questions, each on held-out patients:
  H1 Alignment: does a test patient's MRI land closest to their own pathology?
     Mean percentile rank of the true match vs 0.5 (chance), permutation p (2,000).
  H2 MRI alone from the shared space vs MRI alone from the raw embeddings (same features).
  H3 Fusion in the shared space (both 8-dim embeddings, concatenated) vs the locked fusion.
  Exploratory: cross-modal transfer, a probe trained on pathology embeddings and applied to
  MRI embeddings of test patients (works only if the space is truly shared).

Comparisons also reported: raw-feature baselines with the same inputs, and CCA (PCA 8 per
modality, 4 canonical components) as the classic closed-form shared space.

Usage (from code/locked, on a compute node):  python shared_space.py
Outputs: results/shared_space/{report.md, predictions.csv, retrieval.csv, cache_uni.npz}
"""
import glob
import os
import re
import sys

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robustness import delong_ci, delong_test, fuse  # noqa: E402
from build_predictions import canon  # noqa: E402

ME = "/gpfs/data/torcasso-lab/PERSONAL/olivia"
PT = f"{ME}/shared/patients.csv"
FEAT = f"{ME}/features/uni"
LESION = "/gpfs/data/torcasso-lab/PERSONAL/mahima/mri_embeddings/mri_emb_lesion_fold{k}.csv"
PRED = "predictions.csv"
OUT = "results/shared_space"
MRI_COL, PATH_COL = "mri__nnunet_maxpool_lr", "path__uni_abmil_v2"

SEED, N_SEEDS = 20261202, 5
MAX_TILES, VIEW_FRAC, LESION_DROP = 4000, 0.25, 0.3
PCA_P, D, TAU, STEPS, LR, WD = 16, 8, 0.1, 500, 1e-2, 1e-3
N_PERM = 2000


def mri_key(s):
    m = re.search(r"irb[\s_-]*(13|18)[^0-9]*?0*(\d+)", str(s), re.I)
    return f"{m.group(1)}_{int(m.group(2))}" if m else None


# ------------------------------------------------------------------ data
def load_tiles(keys):
    """{key: (n_tiles, 1024) float32}, at most MAX_TILES per patient, cached."""
    cache = f"{OUT}/cache_uni.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        tiles = {k[2:]: z[k].astype(np.float32) for k in z.files}
        if set(keys) <= set(tiles):
            return {k: tiles[k] for k in keys}
    rng = np.random.default_rng(SEED)
    tiles = {}
    for d in sorted(os.listdir(FEAT)):
        k = canon(d)
        if k not in keys:
            continue
        feats = []
        for f in sorted(glob.glob(os.path.join(FEAT, d, "*.h5"))):
            with h5py.File(f, "r") as h:
                feats.append(h["features"][:])
        if not feats:
            continue
        x = np.concatenate(feats)
        if len(x) > MAX_TILES:
            x = x[rng.choice(len(x), MAX_TILES, replace=False)]
        tiles[k] = x.astype(np.float16)
        print(f"  tiles {k}: {len(x)}")
    np.savez(cache, **{f"k_{k}": v for k, v in tiles.items()})
    return {k: v.astype(np.float32) for k, v in tiles.items()}


def load_lesions(k, keys):
    df = pd.read_csv(LESION.format(k=k))
    ecols = [c for c in df.columns if re.fullmatch(r"e\d+", c)]
    df["key"] = df["cid"].map(mri_key)
    df = df[df["key"].isin(keys)]
    return {p: g[ecols].values.astype(np.float32) for p, g in df.groupby("key")}


# ------------------------------------------------------------------ contrastive heads
def mri_view(L, rng):
    keep = rng.random(len(L)) >= LESION_DROP
    if not keep.any():
        keep[rng.integers(len(L))] = True
    return L[keep].max(0)


def path_view(T, rng):
    n = max(1, int(round(VIEW_FRAC * len(T))))
    return T[rng.choice(len(T), n, replace=False)].mean(0)


def train_heads(Ltr, Ttr, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dm, dp = Ltr[0].shape[1], Ttr[0].shape[1]
    Wm = torch.nn.Linear(dm, D, bias=False)
    Wp = torch.nn.Linear(dp, D, bias=False)
    opt = torch.optim.Adam(list(Wm.parameters()) + list(Wp.parameters()), lr=LR, weight_decay=WD)
    tgt = torch.arange(len(Ltr))
    for _ in range(STEPS):
        xm = torch.tensor(np.stack([mri_view(L, rng) for L in Ltr]))
        xp = torch.tensor(np.stack([path_view(T, rng) for T in Ttr]))
        zm, zp = F.normalize(Wm(xm), dim=1), F.normalize(Wp(xp), dim=1)
        logits = zm @ zp.T / TAU
        loss = (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()

    def embed(W, X):
        with torch.no_grad():
            return F.normalize(W(torch.tensor(np.asarray(X, np.float32))), dim=1).numpy()

    return (lambda X: embed(Wm, X)), (lambda X: embed(Wp, X)), loss.item()


def probe(Xtr, ytr, Xte):
    return LogisticRegression(C=1.0, max_iter=5000).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def pct_rank(S):
    """Percentile rank of the true match (diagonal) in each row, ties counted half."""
    n = len(S)
    out = []
    for i in range(n):
        o = np.delete(S[i], i)
        out.append(((o < S[i, i]).sum() + 0.5 * (o == S[i, i]).sum()) / (n - 1))
    return np.array(out)


# ------------------------------------------------------------------ main
def main():
    os.makedirs(OUT, exist_ok=True)
    pt = pd.read_csv(PT).query("usable == 1")
    pt["key"] = [f"{i}_{c}" for i, c in zip(pt.irb, pt.case)]
    fold = dict(zip(pt.key, pt.fold.astype(int)))
    label = dict(zip(pt.key, pt.target_gg3plus.astype(int)))

    tiles = load_tiles(set(fold))
    rows, sims, ret_rows, notes = [], [], [], []
    for k in range(5):
        les = load_lesions(k, set(fold))
        keys = sorted(set(les) & set(tiles))
        tr = [p for p in keys if fold[p] != k]
        te = [p for p in keys if fold[p] == k]
        ytr = np.array([label[p] for p in tr])

        # MRI: standardize lesions on training lesions
        scm = StandardScaler().fit(np.concatenate([les[p] for p in tr]))
        L = {p: scm.transform(les[p]) for p in keys}
        Mfull = {p: L[p].max(0) for p in keys}

        # Pathology: scaler + PCA fit on training patients' mean tile features
        means = {p: tiles[p].mean(0) for p in keys}
        scp = StandardScaler().fit(np.stack([means[p] for p in tr]))
        pca = PCA(PCA_P, random_state=SEED).fit(scp.transform(np.stack([means[p] for p in tr])))
        T = {p: pca.transform(scp.transform(tiles[p])) for p in keys}  # affine, so means commute
        Pfull = {p: T[p].mean(0) for p in keys}

        # raw-feature baselines, same inputs
        scr = StandardScaler().fit(np.stack([Mfull[p] for p in tr]))
        raw_m = probe(scr.transform(np.stack([Mfull[p] for p in tr])), ytr,
                      scr.transform(np.stack([Mfull[p] for p in te])))
        raw_p = probe(np.stack([Pfull[p] for p in tr]), ytr, np.stack([Pfull[p] for p in te]))

        # contrastive shared space, averaged over seeds at the probability / similarity level
        acc = {n: np.zeros(len(te)) for n in ("cl_mri", "cl_path", "cl_fusion", "cl_cross")}
        S_te = np.zeros((len(te), len(te)))
        S_tr = np.zeros((len(tr), len(tr)))
        losses = []
        for s in range(N_SEEDS):
            em, ep, loss = train_heads([L[p] for p in tr], [T[p] for p in tr], SEED + s)
            losses.append(loss)
            zm_tr, zp_tr = em([Mfull[p] for p in tr]), ep([Pfull[p] for p in tr])
            zm_te, zp_te = em([Mfull[p] for p in te]), ep([Pfull[p] for p in te])
            acc["cl_mri"] += probe(zm_tr, ytr, zm_te) / N_SEEDS
            acc["cl_path"] += probe(zp_tr, ytr, zp_te) / N_SEEDS
            acc["cl_fusion"] += probe(np.hstack([zm_tr, zp_tr]), ytr, np.hstack([zm_te, zp_te])) / N_SEEDS
            acc["cl_cross"] += probe(zp_tr, ytr, zm_te) / N_SEEDS
            S_te += zm_te @ zp_te.T / N_SEEDS
            S_tr += zm_tr @ zp_tr.T / N_SEEDS

        # CCA: PCA 8 per modality (fit on training), 4 canonical components
        pm8 = PCA(8, random_state=SEED).fit(scr.transform(np.stack([Mfull[p] for p in tr])))
        pp8 = PCA(8, random_state=SEED).fit(np.stack([Pfull[p] for p in tr]))
        cm = lambda ps: pm8.transform(scr.transform(np.stack([Mfull[p] for p in ps])))  # noqa: E731
        cp = lambda ps: pp8.transform(np.stack([Pfull[p] for p in ps]))  # noqa: E731
        cca = CCA(4, max_iter=2000).fit(cm(tr), cp(tr))
        um_tr, up_tr = cca.transform(cm(tr), cp(tr))
        um_te, up_te = cca.transform(cm(te), cp(te))
        cca_m = probe(um_tr, ytr, um_te)
        cca_f = probe(np.hstack([um_tr, up_tr]), ytr, np.hstack([um_te, up_te]))
        nrm = lambda U: U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)  # noqa: E731
        S_cca = nrm(um_te) @ nrm(up_te).T

        for i, p in enumerate(te):
            rows.append({"key": p, "fold": k, "label": label[p], "raw_mri": raw_m[i], "raw_path": raw_p[i],
                         **{n: acc[n][i] for n in acc}, "cca_mri": cca_m[i], "cca_fusion": cca_f[i]})
        sims.append((S_te, S_cca))
        r_te, r_tr, r_cca = pct_rank(S_te), pct_rank(S_tr), pct_rank(S_cca)
        ret_rows.append({"fold": k, "n_train": len(tr), "n_test": len(te),
                         "final_loss_mean": np.mean(losses), "chance_loss": np.log(len(tr)),
                         "train_pct_rank": r_tr.mean(), "test_pct_rank": r_te.mean(),
                         "test_top1": float((S_te.argmax(1) == np.arange(len(te))).mean()),
                         "cca_test_pct_rank": r_cca.mean()})
        print(f"fold {k}: train {len(tr)}, test {len(te)}, loss {np.mean(losses):.3f} "
              f"(chance {np.log(len(tr)):.3f}), test pct rank {r_te.mean():.3f}")

    df = pd.DataFrame(rows)
    df["raw_fusion"] = fuse(df["raw_mri"], df["raw_path"])
    df.to_csv(f"{OUT}/predictions.csv", index=False)
    ret = pd.DataFrame(ret_rows)
    ret.to_csv(f"{OUT}/retrieval.csv", index=False)

    # H1: pooled held-out retrieval vs chance, permutation within folds
    def pooled(mats):
        return np.concatenate([pct_rank(S) for S in mats]).mean()

    rng = np.random.default_rng(SEED)
    res = {}
    for name, idx in (("contrastive", 0), ("cca", 1)):
        mats = [s[idx] for s in sims]
        obs = pooled(mats)
        null = []
        for _ in range(N_PERM):
            perm = []
            for S in mats:
                perm.append(S[:, rng.permutation(len(S))])
            null.append(pooled(perm))
        res[name] = (obs, (np.sum(np.array(null) >= obs) + 1) / (N_PERM + 1))

    # AUCs, joined with the locked predictions on the same patients
    lk = pd.read_csv(PRED)[["key", MRI_COL, PATH_COL]]
    m = df.merge(lk, on="key", how="left")
    if m[[MRI_COL, PATH_COL]].isna().any().any():
        print("WARNING: some patients missing from predictions.csv")
    y = m["label"].values
    locked_f = fuse(m[MRI_COL], m[PATH_COL])
    models = [("Locked MRI alone", m[MRI_COL].values), ("Locked pathology alone (ABMIL)", m[PATH_COL].values),
              ("Locked fusion", locked_f),
              ("Raw MRI, same features", m["raw_mri"].values), ("Raw mean UNI pathology", m["raw_path"].values),
              ("Raw fusion (mean log-odds)", m["raw_fusion"].values),
              ("Contrastive: MRI from shared space (H2)", m["cl_mri"].values),
              ("Contrastive: pathology from shared space", m["cl_path"].values),
              ("Contrastive: fusion in shared space (H3)", m["cl_fusion"].values),
              ("Contrastive: cross-modal, path probe on MRI (exploratory)", m["cl_cross"].values),
              ("CCA: MRI", m["cca_mri"].values), ("CCA: fusion", m["cca_fusion"].values)]
    lines = ["# Contrastive shared space on frozen embeddings", "",
             f"Patients: {len(m)} ({int(y.sum())} grade group 3+). Seeds {N_SEEDS}, base {SEED}.", "",
             "## H1 Alignment (held-out retrieval)", "",
             f"* Contrastive: mean percentile rank of the true match {res['contrastive'][0]:.3f} "
             f"(chance 0.5), permutation p = {res['contrastive'][1]:.4f}",
             f"* CCA: {res['cca'][0]:.3f}, p = {res['cca'][1]:.4f}", "",
             "```", ret.round(3).to_string(index=False), "```", "",
             "## Prediction (AUC, held out)", "",
             "| Model | AUC [95% CI] | vs locked fusion | p | vs raw counterpart | p |", "|---|---|---|---|---|---|"]
    raw_of = {"Contrastive: MRI from shared space (H2)": m["raw_mri"].values,
              "Contrastive: pathology from shared space": m["raw_path"].values,
              "Contrastive: fusion in shared space (H3)": m["raw_fusion"].values,
              "CCA: MRI": m["raw_mri"].values, "CCA: fusion": m["raw_fusion"].values,
              "Contrastive: cross-modal, path probe on MRI (exploratory)": m["raw_mri"].values}
    for name, s in models:
        a, _, lo, hi = delong_ci(y, s)
        d1, p1 = delong_test(y, s, locked_f) if name != "Locked fusion" else (0.0, float("nan"))
        d2, p2 = delong_test(y, s, raw_of[name]) if name in raw_of else (float("nan"), float("nan"))
        lines.append(f"| {name} | {a:.3f} [{lo:.3f}, {hi:.3f}] | {d1:+.3f} | {p1:.3f} | "
                     + (f"{d2:+.3f} | {p2:.3f} |" if name in raw_of else " |  |"))
    lines += ["", "Raw counterpart: the same inputs without the shared space (cross-modal is compared "
              "with raw MRI). Secondary analysis; the locked result is unchanged.",
              "Read H1 first: only held-out retrieval shows real alignment. Training pairs are easy to "
              "memorize, so a low training loss and even the cross-modal probe can look good without it."]
    open(f"{OUT}/report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved to {OUT}/")


if __name__ == "__main__":
    main()
