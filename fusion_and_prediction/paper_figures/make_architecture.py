"""Figure 3 (revised): architecture of the implemented pipeline."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1]
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 9})
MRI, PATH, FUS, INK = "#1F8A8A", "#6B3FA0", "#D9577E", "#1F1B2E"
MRI_L, PATH_L, FUS_L, GRAY_L = "#DDF0F0", "#E9E1F4", "#FBE3EA", "#EFEFEF"
fig, ax = plt.subplots(figsize=(7.4, 4.4)); ax.set_xlim(0, 14); ax.set_ylim(0, 8.6); ax.axis("off")


def box(x, y, w, h, t, fc, ec, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=1.1, ls=ls))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.0, weight="bold" if bold else "normal")


def arr(x1, y1, x2, y2, ls="-", c=INK):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, lw=1.0, color=c, ls=ls))


# MRI row
ax.text(0.1, 8.25, "MRI branch", color=MRI, weight="bold", fontsize=10)
box(0.1, 6.4, 2.3, 1.5, "T2 + ADC volumes\nand cancer\noutlines", MRI_L, MRI)
box(2.9, 6.4, 2.4, 1.5, "nnU-Net, trained per\nfold to segment\ncancer", MRI_L, MRI)
box(5.8, 6.4, 2.4, 1.5, "Lesion embeddings:\nlast decoder stage,\nmean per outline", MRI_L, MRI)
box(8.7, 6.4, 2.3, 1.5, "Patient pooling\n(mean, max, ...)\n+ prediction head", MRI_L, MRI)
for x1, x2 in ((2.4, 2.9), (5.3, 5.8), (8.2, 8.7)): arr(x1, 7.15, x2, 7.15)
# pathology row
ax.text(0.1, 3.55, "Pathology branch", color=PATH, weight="bold", fontsize=10)
box(0.1, 1.7, 2.3, 1.5, "Whole-slide\nimages, 128 µm\ntissue tiles", PATH_L, PATH)
box(2.9, 1.7, 2.4, 1.5, "Frozen UNI or\nCONCH tile\nfeatures", PATH_L, PATH)
box(5.8, 1.7, 2.4, 1.5, "Gated ABMIL,\ntrained per fold:\npatient embedding", PATH_L, PATH)
box(8.7, 1.7, 2.3, 1.5, "Prediction head\n(ABMIL, LR,\nRF, ...)", PATH_L, PATH)
for x1, x2 in ((2.4, 2.9), (5.3, 5.8), (8.2, 8.7)): arr(x1, 2.45, x2, 2.45)
# fusion
box(11.6, 3.85, 2.3, 1.8, "Late fusion\n(rank average,\nother fixed rules)\nGG2 vs GG3+", FUS_L, FUS, bold=True)
arr(9.85, 6.4, 12.3, 5.65); arr(9.85, 3.2, 12.3, 3.85)
# early fusion
box(11.6, 6.6, 2.3, 1.1, "Early fusion:\nconcatenated\nfeatures", GRAY_L, "#888888")
arr(11.0, 7.15, 11.6, 7.15, c="#888888")
# contrastive (dashed)
box(5.8, 4.15, 2.4, 1.3, "Contrastive alignment\n(InfoNCE, shared\n128-d space)", "white", "#888888", ls="--")
arr(7.0, 6.4, 7.0, 5.45, ls="--", c="#888888"); arr(7.0, 3.2, 7.0, 4.15, ls="--", c="#888888")
ax.text(5.5, 4.8, "implemented,\nevaluation\npending", ha="right", va="center", fontsize=7, color="#666666", style="italic")
ax.text(0.1, 0.25, "Every trained component is fitted per fold on that fold's training patients; all evaluation uses each fold's held-out patients.",
        fontsize=7.5, color="#444444", style="italic")
fig.savefig(OUT, dpi=300, bbox_inches="tight")
