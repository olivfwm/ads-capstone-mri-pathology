#!/usr/bin/env python
"""
Slide versions of the figures for Olivia's slides (8, 10, 11), with large fonts.
Reads only saved outputs; recomputes nothing that the paper reports differently.

  slide08_roc.png          ROC curves, MRI vs pathology vs fixed fusion
  slide10_null.png         permutation test (best of 30 candidates under shuffled labels)
  slide10_by_study.png     AUC by source study, three bars per study
  slide11_scatter.png      MRI score vs pathology score per patient, agree / disagree quadrants

Also prints the numbers needed for slide 11's text.

Usage (from code/locked):  python slide_figures.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robustness import auc, fuse  # noqa: E402

PRED, RES, OUT = "predictions.csv", "results", "results/slides"
MRI, PATH = "mri__nnunet_maxpool_lr", "path__uni_abmil_v2"
BLUE, ORANGE, GRAY, LIGHT = "#257de0", "#f47230", "#8a8a8a", "#c9c9c9"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#bbbbbb"})
os.makedirs(OUT, exist_ok=True)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


df = pd.read_csv(PRED)
df = df[df[MRI].notna() & df[PATH].notna()].reset_index(drop=True)
y = df["label"].values.astype(int)
sm, sp = df[MRI].values.astype(float), df[PATH].values.astype(float)
sf = fuse(sm, sp)
print(f"Patients with both: {len(df)} ({y.sum()} grade group 3+)")

# ---------------------------------------------------------------- slide 8: ROC
def roc(y, s):
    o = np.argsort(-s)
    ys = y[o]
    return (np.r_[0, np.cumsum(1 - ys) / (1 - ys).sum()], np.r_[0, np.cumsum(ys) / ys.sum()])

fig, ax = plt.subplots(figsize=(7.5, 7))
for s, name, c, lw, ls in ((sm, "MRI", "#555555", 2.5, "-"), (sp, "Pathology", "#9a9a9a", 2.5, (0, (4, 2))),
                           (sf, "Fixed fusion", BLUE, 4, "-")):
    fx, fy = roc(y, s)
    ax.plot(fx, fy, color=c, lw=lw, ls=ls, label=f"{name}  {auc(y, s):.2f}", drawstyle="steps-post")
ax.plot([0, 1], [0, 1], ls=":", color=LIGHT, lw=1.5)
ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
ax.legend(frameon=False, loc="lower right", title="AUC", title_fontsize=16)
clean(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/slide08_roc.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- slide 10: permutation null
null = pd.read_csv(f"{RES}/permutation_null.csv")
sel = json.load(open(f"{RES}/summary.json"))["selection"]
lk = float(sel["locked_auc"])
share = (null["null_max_auc"] >= lk).mean()
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.hist(null["null_max_auc"], bins=40, color=LIGHT)
ax.axvline(lk, color=BLUE, lw=4)
ax.text(lk, ax.get_ylim()[1] * 0.97, f"  Our result {lk:.2f}", color=BLUE, va="top", ha="left", fontsize=18)
ax.text(0.02, 0.97, "Best of 30 pipelines,\nlabels shuffled 1,000 times", transform=ax.transAxes,
        va="top", color=INK2, fontsize=16)
ax.set(xlabel="AUC", ylabel="Shuffles")
clean(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/slide10_null.png", dpi=200)
plt.close(fig)
print(f"Shuffles matching or beating our result: {share:.1%}")

# ---------------------------------------------------------------- slide 10: by study
st = df["study"].astype(str).values
levels = sorted(set(st))
fig, ax = plt.subplots(figsize=(8, 5.5))
w = 0.26
for j, (s, name, c) in enumerate(((sm, "MRI", "#555555"), (sp, "Pathology", "#b5b5b5"), (sf, "Fixed fusion", BLUE))):
    vals = [auc(y[st == lv], s[st == lv]) for lv in levels]
    xs = np.arange(len(levels)) + (j - 1) * w
    ax.bar(xs, vals, width=w - 0.03, color=c, label=name)
    for xx, v in zip(xs, vals):
        ax.text(xx, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=15, color=INK)
labels = [f"IRB{lv}\n(n = {(st == lv).sum()})" for lv in levels]
ax.set_xticks(range(len(levels)))
ax.set_xticklabels(labels)
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("AUC")
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=3, loc="upper center", fontsize=16)
clean(ax)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f"{OUT}/slide10_by_study.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- slide 11: agree / disagree
# Each score as a percentile among the 47 patients; "high" = above that modality's median.
pm = stats.rankdata(sm) / len(sm) * 100
pp = stats.rankdata(sp) / len(sp) * 100
pf = stats.rankdata(sf) / len(sf) * 100
hm, hp, hf = pm > 50, pp > 50, pf > 50
agree = hm == hp
fig, ax = plt.subplots(figsize=(8, 7))
ax.axvline(50, color=LIGHT, lw=1.5)
ax.axhline(50, color=LIGHT, lw=1.5)
for lab, c, name, mk in ((0, GRAY, "Grade group 2", "o"), (1, ORANGE, "Grade group 3+", "o")):
    k = y == lab
    ax.scatter(pm[k], pp[k], s=110, color=c, edgecolor="white", linewidth=1.5, label=name, zorder=3)
for (x0, y0, txt) in ((75, 75, "Both high"), (25, 25, "Both low"), (75, 25, "Disagree"), (25, 75, "Disagree")):
    ax.text(x0, y0, txt, ha="center", va="center", fontsize=17, color=INK2, alpha=0.55, zorder=1)
ax.set(xlim=(0, 101), ylim=(0, 101), xlabel="MRI score (percentile)", ylabel="Pathology score (percentile)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=16)
clean(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/slide11_scatter.png", dpi=200)
plt.close(fig)

# numbers for slide 11
rho_all = stats.spearmanr(sm, sp).correlation
rho_pos = stats.spearmanr(sm[y == 1], sp[y == 1]).correlation
rho_neg = stats.spearmanr(sm[y == 0], sp[y == 0]).correlation
dis = ~agree
def correct(h):
    return int((h == (y == 1))[dis].sum())
print("\nSlide 11 numbers (high = above the median of that score)")
print(f"  Spearman MRI vs pathology: all {rho_all:+.2f} | GG3+ {rho_pos:+.2f} | GG2 {rho_neg:+.2f}")
print(f"  Agree: {int(agree.sum())} patients, of whom correct {int((hm == (y == 1))[agree].sum())}")
print(f"  Disagree: {int(dis.sum())} patients; correct calls: MRI {correct(hm)}, "
      f"pathology {correct(hp)}, fixed fusion {correct(hf)}")
gg3 = y == 1
print(f"  GG3+ patients flagged high by MRI only {int((hm & ~hp & gg3).sum())}, "
      f"by pathology only {int((hp & ~hm & gg3).sum())}, by both {int((hm & hp & gg3).sum())}, "
      f"by neither {int((~hm & ~hp & gg3).sum())}")
print(f"\nSaved to {OUT}/")
