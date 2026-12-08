#!/usr/bin/env python
"""
Patient-level gated ABMIL on UNI tile embeddings.

Bag   = all tiles from all of a patient's slides (randomly capped at --max-tiles).
Label = target_gg3plus from patients.csv (1 = worst tumor 4+3 or worse, 0 = 3+4).
CV    = the 'fold' column in patients.csv, so every layer uses the same patients.

For each fold k: train on the other folds, predict fold k, and export a 512-dim
patient embedding (the attention-pooled representation) for every patient from
that fold's model. Dhanush can fuse fold k using emb_fold{k}.npz: rows marked
split=train for training, split=test for evaluation.

Outputs in results/<name>/:
  oof_predictions.csv   one out-of-fold probability per patient
  metrics.json          per-fold and pooled AUC / balanced accuracy
  fold{k}_model.pt      model weights
  emb_fold{k}.npz       cases, embeddings, split, prob
  config.json

Usage:
  python train_abmil.py --smoke         # pipeline check on whatever patients have features
  python train_abmil.py --name uni_v1   # real 5-fold run
"""
import argparse
import glob
import json
import os
import time

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ME = "/gpfs/data/torcasso-lab/PERSONAL/olivia"


class GatedABMIL(nn.Module):
    """Ilse et al. (2018) gated attention MIL."""

    def __init__(self, in_dim=1024, hid=512, att=256, dropout=0.25):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(), nn.Dropout(dropout))
        self.att_a = nn.Sequential(nn.Linear(hid, att), nn.Tanh(), nn.Dropout(dropout))
        self.att_b = nn.Sequential(nn.Linear(hid, att), nn.Sigmoid(), nn.Dropout(dropout))
        self.att_c = nn.Linear(att, 1)
        self.head = nn.Linear(hid, 1)

    def forward(self, x):                      # x: (n_tiles, in_dim)
        h = self.fc(x)                         # (n_tiles, hid)
        a = self.att_c(self.att_a(h) * self.att_b(h)).squeeze(-1)
        a = torch.softmax(a, dim=0)            # attention weight per tile
        m = (a.unsqueeze(-1) * h).sum(0)       # patient embedding (hid,)
        return self.head(m).squeeze(-1), a, m


def load_bag(case_dir, max_tiles, rng):
    files = sorted(glob.glob(f"{case_dir}/*.h5"))
    if not files:
        return None, 0
    feats = []
    for f in files:
        with h5py.File(f, "r") as h:
            feats.append(h["features"][:])
    x = np.concatenate(feats)
    n_slides = len(files)
    if len(x) > max_tiles:
        x = x[np.sort(rng.choice(len(x), max_tiles, replace=False))]
    return x.astype(np.float16), n_slides


def metrics(y, p):
    out = {"n": int(len(y)), "n_pos": int(np.sum(y))}
    if len(set(y)) == 2:
        out["auc"] = float(roc_auc_score(y, p))
        out["balanced_acc"] = float(balanced_accuracy_score(y, (np.array(p) >= 0.5).astype(int)))
    return out


def run_fold(train_ids, test_ids, bags, labels, a, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    in_dim = next(iter(bags.values())).shape[1]
    model = GatedABMIL(in_dim=in_dim, hid=a.hid, dropout=a.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)

    y_tr = np.array([labels[c] for c in train_ids])
    pos_w = (y_tr == 0).sum() / max(1, (y_tr == 1).sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_w, device=device, dtype=torch.float32))

    for ep in range(a.epochs):
        model.train()
        total = 0.0
        for c in rng.permutation(train_ids):
            x = bags[c]
            if len(x) > a.train_tiles:   # random tile subset each epoch = augmentation
                x = x[rng.choice(len(x), a.train_tiles, replace=False)]
            x = torch.from_numpy(x).to(device).float()
            y = torch.tensor(float(labels[c]), device=device)
            logit, _, _ = model(x)
            loss = loss_fn(logit, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        if ep == 0 or (ep + 1) % 5 == 0 or ep == a.epochs - 1:
            print(f"    epoch {ep + 1:3d}/{a.epochs}  train loss {total / len(train_ids):.4f}")

    model.eval()
    out = {}
    with torch.inference_mode():
        for c in list(train_ids) + list(test_ids):
            logit, _, m = model(torch.from_numpy(bags[c]).to(device).float())
            out[c] = (torch.sigmoid(logit).item(), m.cpu().numpy())
    return model, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default=f"{ME}/features/uni")
    p.add_argument("--patients", default=f"{ME}/labels/patients.csv")
    p.add_argument("--out", default=f"{ME}/results/abmil")
    p.add_argument("--name", default=time.strftime("run_%Y%m%d_%H%M"))
    p.add_argument("--smoke", action="store_true",
                   help="train and test on all available patients for 3 epochs (pipeline check only)")
    p.add_argument("--max-tiles", type=int, default=32000, help="tiles kept in memory per patient")
    p.add_argument("--train-tiles", type=int, default=8000, help="tiles sampled per patient per step")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--hid", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(a.out, "smoke" if a.smoke else a.name)
    os.makedirs(out_dir, exist_ok=True)

    pts = pd.read_csv(a.patients)
    pts = pts[pts["usable"] == 1]
    labels, folds, bags = {}, {}, {}
    rng = np.random.default_rng(a.seed)
    print(f"Loading bags from {a.features}")
    for _, r in pts.iterrows():
        c = r["path_folder"]
        x, n_slides = load_bag(os.path.join(a.features, c), a.max_tiles, rng)
        if x is None:
            continue
        bags[c], labels[c], folds[c] = x, int(r["target_gg3plus"]), int(r["fold"])
        print(f"  {c}: {n_slides} slides, {len(x)} tiles, label {labels[c]}, fold {folds[c]}")
    print(f"Patients with features: {len(bags)} of {len(pts)} | device: {device}")
    if not bags:
        raise SystemExit("No feature files found.")

    if a.smoke:
        a.epochs = min(a.epochs, 3)
        plan = [("smoke", list(bags), list(bags))]
    else:
        plan = []
        for k in sorted(set(folds.values())):
            tr = [c for c in bags if folds[c] != k]
            te = [c for c in bags if folds[c] == k]
            if not te or len({labels[c] for c in tr}) < 2:
                print(f"  skip fold {k}: {len(te)} test patients, training classes {sorted({labels[c] for c in tr})}")
                continue
            plan.append((k, tr, te))

    rows, fold_metrics = [], {}
    for k, tr, te in plan:
        print(f"\n== fold {k}: {len(tr)} train / {len(te)} test")
        model, out = run_fold(tr, te, bags, labels, a, device, a.seed + (0 if k == "smoke" else k))
        torch.save(model.state_dict(), os.path.join(out_dir, f"fold{k}_model.pt"))
        cases = tr + [c for c in te if c not in tr]
        np.savez(os.path.join(out_dir, f"emb_fold{k}.npz"),
                 cases=np.array(cases),
                 emb=np.stack([out[c][1] for c in cases]),
                 split=np.array(["test" if c in te else "train" for c in cases]),
                 prob=np.array([out[c][0] for c in cases]),
                 label=np.array([labels[c] for c in cases]))
        y = [labels[c] for c in te]
        pr = [out[c][0] for c in te]
        fold_metrics[str(k)] = metrics(y, pr)
        print(f"   test: {fold_metrics[str(k)]}")
        rows += [{"case": c, "fold": k, "target": labels[c], "prob": out[c][0]} for c in te]

    oof = pd.DataFrame(rows)
    oof.to_csv(os.path.join(out_dir, "oof_predictions.csv"), index=False)
    summary = {"folds": fold_metrics,
               "pooled": metrics(oof["target"].values, oof["prob"].values) if len(oof) else {}}
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(a), f, indent=2)
    print(f"\nPooled out-of-fold: {summary['pooled']}")
    if a.smoke:
        print("Smoke run: train and test are the same patients, so these numbers mean nothing.")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
