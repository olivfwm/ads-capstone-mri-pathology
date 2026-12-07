#!/usr/bin/env python3
"""
Pool FROZEN UNI / CONCH tile features into one vector per patient. No ABMIL, no training.

For every patient in patients.csv (path_folder column), reads all slide files
    <features-root>/<encoder>/<path_folder>/*.h5   (dataset "features": tiles x dims)
stacks every tile from every slide and saves, per patient:
    mean, std, p90 (90th percentile per dimension), n_tiles, n_slides
to <out>/pooled_<encoder>.npz  (plain numeric / string arrays, no pickle).

Runs on CPU with the cluster's Python 3.6 venv (numpy, pandas, h5py). Typical size of output: < 1 MB.

    python3 pool_tile_features.py                       # both encoders, defaults below
    python3 pool_tile_features.py --encoders uni --check # print the h5 layout of the first patient and stop
"""
import argparse
import glob
import os
import time

import h5py
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--features-root", default="/gpfs/data/torcasso-lab/PERSONAL/olivia/features")
ap.add_argument("--table", default="/gpfs/data/torcasso-lab/PERSONAL/olivia/shared/patients.csv")
ap.add_argument("--encoders", nargs="+", default=["uni", "conch"])
ap.add_argument("--key", default="features", help="h5 dataset holding the tile features")
ap.add_argument("--max-tiles", type=int, default=0, help="random subsample per patient if > 0 (memory safety); 0 = all tiles")
ap.add_argument("--out", default=".")
ap.add_argument("--check", action="store_true")
a = ap.parse_args()


def log(m):
    print(time.strftime("[%H:%M:%S] ") + str(m), flush=True)


table = pd.read_csv(a.table)
folders = [str(p) for p in table["path_folder"].dropna().unique()]
os.makedirs(a.out, exist_ok=True)
rng = np.random.RandomState(0)

for enc in a.encoders:
    root = os.path.join(a.features_root, enc)
    log("encoder %s: %d patient folders listed in patients.csv, reading %s" % (enc, len(folders), root))
    cases, means, stds, p90s, ntiles, nslides, missing = [], [], [], [], [], [], []
    for i, pf in enumerate(folders):
        files = sorted(glob.glob(os.path.join(root, pf, "*.h5")))
        if not files:
            missing.append(pf)
            continue
        if a.check:
            with h5py.File(files[0], "r") as h:
                log("first file: %s" % files[0])
                h.visit(lambda name: print("   ", name, getattr(h[name], "shape", ""), getattr(h[name], "dtype", "")))
            raise SystemExit
        parts = []
        for f in files:
            with h5py.File(f, "r") as h:
                x = np.asarray(h[a.key][:], dtype=np.float32)
            parts.append(x.reshape(-1, x.shape[-1]))
        X = np.concatenate(parts, 0)
        if a.max_tiles and len(X) > a.max_tiles:
            X = X[rng.choice(len(X), a.max_tiles, replace=False)]
        cases.append(pf)
        means.append(X.mean(0))
        stds.append(X.std(0))
        p90s.append(np.percentile(X, 90, axis=0))
        ntiles.append(len(X))
        nslides.append(len(files))
        log("  %s (%d/%d): %d slides, %d tiles, dim %d" % (pf, i + 1, len(folders), len(files), len(X), X.shape[1]))
    out = os.path.join(a.out, "pooled_%s.npz" % enc)
    np.savez_compressed(out, cases=np.array(cases, dtype="U64"), mean=np.stack(means).astype(np.float32),
                        std=np.stack(stds).astype(np.float32), p90=np.stack(p90s).astype(np.float32),
                        n_tiles=np.array(ntiles), n_slides=np.array(nslides))
    log("saved %s: %d patients; no feature files for %d: %s" % (out, len(cases), len(missing), missing))
