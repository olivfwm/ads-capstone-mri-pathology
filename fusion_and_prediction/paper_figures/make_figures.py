"""Figures for the final paper (Findings section). Reads the result CSVs in the outputs folder."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = sys.argv[1]; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555555", "axes.labelcolor": "#222222", "xtick.color": "#333333", "ytick.color": "#333333",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
MRI, PATH, FUS, INK, GRID, AMB = "#1F8A8A", "#6B3FA0", "#D9577E", "#1F1B2E", "#DDDDDD", "#C9831F"
PATH2 = "#B49BD6"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)


# ---------- Fig A: pathology heads (AUC + 95% CI) ----------
S = pd.read_csv(os.path.join(ROOT, "prediction_heads", "results_summary.csv"))
nice = {"ABMIL_original": "ABMIL (original)", "RandomForest": "Random forest", "LR_L2_innerCV": "LR, inner-CV C",
        "LR_L2_strong(C=0.01)": "LR, C = 0.01", "PCA8+LR": "PCA-8 + LR", "LDA_shrinkage": "Shrinkage LDA",
        "LinearSVM": "Linear SVM", "kNN5_cosine": "kNN-5 (cosine)"}
order = list(nice)
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for j, (enc, col, lab, off) in enumerate((("uni_v1", PATH, "UNI (n = 36)", -0.17), ("conch_v1", PATH2, "CONCH (n = 35)", 0.17))):
    d = S[S.encoder == enc].set_index("head").loc[order]
    yy = np.arange(len(order)) + off
    ax.errorbar(d.AUC, yy, xerr=[d.AUC - d.AUC_CI_low, d.AUC_CI_high - d.AUC], fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=0, ms=5, label=lab)
ax.axvline(0.5, color=INK, ls="--", lw=0.9); ax.text(0.5, -0.9, "chance", ha="center", fontsize=8, color="#555555")
ax.set_yticks(range(len(order))); ax.set_yticklabels([nice[o] for o in order]); ax.invert_yaxis()
ax.set_xlim(0.3, 0.9); ax.set_xlabel("Out-of-fold AUC (95% bootstrap CI)"); ax.grid(axis="x", color=GRID, lw=0.6)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
save(fig, "fig_path_heads.png")

# ---------- Fig B: MRI 66 models ----------
M = pd.read_csv(os.path.join(ROOT, "mri_patient_heads", "mri_heads_summary.csv")).sort_values("auc", ascending=False).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6.5, 3.4))
cols = [FUS if p else MRI for p in M.primary]; cols[0] = AMB
ax.bar(np.arange(len(M)), M.auc, color=cols, width=0.8)
ax.axhline(0.5, color=INK, ls="--", lw=0.9)
ax.set_xlim(-1, len(M)); ax.set_ylim(0, 0.8); ax.set_xticks([]); ax.set_xlabel(f"{len(M)} MRI-only models, sorted by out-of-fold AUC (n = 48)")
ax.set_ylabel("AUC"); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([0], [0], color=AMB, lw=6), Line2D([0], [0], color=FUS, lw=6), Line2D([0], [0], color=MRI, lw=6),
                   Line2D([0], [0], color=INK, ls="--", lw=1)],
          labels=["Best by AUC (max pool, LR)", "Pre-specified (mean pool + size, LR)", "Other models", "Chance (0.5)"],
          frameon=False, fontsize=8.5, loc="upper right", ncol=2)
save(fig, "fig_mri_models.png")

# ---------- Fig C: fusion vs single modality on the same patients ----------
R = pd.read_csv(os.path.join(ROOT, "late_fusion_best_heads", "fusion_best_heads_results.csv"))
pairs = [("uni_v1 RandomForest", "UNI random forest"), ("conch_v1 ABMIL_original", "CONCH ABMIL"), ("uni_v1 ABMIL_original", "UNI ABMIL")]
fig, ax = plt.subplots(figsize=(6.5, 3.6)); w = 0.25
for i, (pk, pn) in enumerate(pairs):
    d = R[R.pathology == pk].set_index("rule")
    vals = [d.loc["pathology only", "auc"], d.loc["MRI only", "auc"], d.loc["rank average", "auc"]]
    for j, (v, c) in enumerate(zip(vals, (PATH, MRI, FUS))):
        ax.bar(i + (j - 1) * w, v, w * 0.92, color=c); ax.text(i + (j - 1) * w, v + 0.012, f"{v:.2f}", ha="center", fontsize=8.5)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{pn}\n(n = {int(R[R.pathology == pk].n.iloc[0])})" for pk, pn in pairs])
ax.set_ylim(0, 0.9); ax.set_ylabel("Out-of-fold AUC"); ax.axhline(0.5, color=INK, ls="--", lw=0.9)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([0], [0], color=c, lw=6) for c in (PATH, MRI, FUS)],
          labels=["Pathology only", "MRI only (same patients)", "Fusion (rank average)"], frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
save(fig, "fig_fusion_bars.png")

# ---------- Fig D: forest plot ----------
Fr = [("MRI, pre-specified (n = 48)", "MRI", 0.545, 0.372, 0.706), ("MRI, best of 66 (n = 48)", "MRI", 0.662, 0.514, 0.812),
      ("UNI random forest (n = 36)", "PATH", 0.656, 0.475, 0.827), ("CONCH ABMIL (n = 35)", "PATH", 0.620, 0.415, 0.803),
      ("Fusion, pre-specified: UNI + MRI (n = 35)", "FUS", 0.623, 0.416, 0.812), ("Fusion, pre-specified: CONCH + MRI (n = 34)", "FUS", 0.639, 0.442, 0.819),
      ("MRI, best, fusion subset (n = 35)", "MRI", 0.713, 0.529, 0.873), ("Fusion: UNI RF + MRI, rank average (n = 35)", "FUS", 0.738, 0.549, 0.903),
      ("Fusion: CONCH ABMIL + MRI, rank average (n = 34)", "FUS", 0.734, 0.560, 0.891)]
cmap = {"MRI": MRI, "PATH": PATH, "FUS": FUS}
fig, ax = plt.subplots(figsize=(6.5, 3.9))
for i, (lab, m, auc, lo, hi) in enumerate(Fr):
    ax.plot([lo, hi], [i, i], color=cmap[m], lw=5, solid_capstyle="butt", alpha=0.85); ax.plot([auc], [i], "|", color=INK, ms=13, mew=2)
    ax.text(0.925, i, f"{auc:.2f} [{lo:.2f}, {hi:.2f}]", va="center", fontsize=8.5)
ax.axvline(0.5, color=INK, ls="--", lw=0.9)
ax.set_yticks(range(len(Fr))); ax.set_yticklabels([f[0] for f in Fr], fontsize=9); ax.invert_yaxis()
ax.set_xlim(0.3, 1.08); ax.set_xticks(np.arange(0.3, 1.01, 0.1)); ax.set_xlabel("Out-of-fold AUC with 95% bootstrap CI (dashed line: chance)")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
save(fig, "fig_forest.png")

# ---------- Fig E: complementarity scatter ----------
F = pd.read_csv(os.path.join(ROOT, "late_fusion_best_heads", "oof_fusion_best_heads.csv"))
def get(ph, r): return F[(F.pathology == ph) & (F.rule == r)].set_index("cid").sort_index()
P, Mm = get("uni_v1 RandomForest", "pathology only"), get("uni_v1 RandomForest", "MRI only")
rp = (P.p.rank().values - 0.5) / len(P); rm = (Mm.p.rank().values - 0.5) / len(Mm); y = Mm.y.values
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.axvline(0.5, color="#999999", lw=0.8); ax.axhline(0.5, color="#999999", lw=0.8)
ax.scatter(rm[y == 0], rp[y == 0], s=42, facecolors="white", edgecolors=INK, lw=1.1, label="GG2 (n = %d)" % (y == 0).sum())
ax.scatter(rm[y == 1], rp[y == 1], s=42, color=FUS, edgecolors=INK, lw=0.6, label="GG3+ (n = %d)" % (y == 1).sum())
for (x0, y0, t) in ((0.75, 0.97, "both high"), (0.25, 0.03, "both low"), (0.25, 0.97, "pathology high,\nMRI low"), (0.75, 0.03, "MRI high,\npathology low")):
    ax.text(x0, y0, t, ha="center", va="center", fontsize=8, color="#555555", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
ax.set_xlim(0, 1); ax.set_ylim(-0.06, 1.06); ax.set_xlabel("MRI score (rank percentile)"); ax.set_ylabel("Pathology score (rank percentile)")
ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
save(fig, "fig_complementarity.png")

# ---------- Fig F: decision support ----------
A = pd.read_csv(os.path.join(ROOT, "paper_analyses", "results", "agreement.csv"))
Rc = pd.read_csv(os.path.join(ROOT, "paper_analyses", "results", "reclassification.csv"))
names = ["UNI random forest", "CONCH ABMIL", "UNI ABMIL"]
fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.2), sharey=True)
for i, n in enumerate(names):
    d = Rc[Rc.pathology == n].set_index("model")
    for j, (mn, c) in enumerate((("Pathology only", PATH), ("MRI only", MRI), ("Fusion (rank average)", FUS))):
        v = d.loc[mn, "accuracy"]; axs[0].bar(i + (j - 1) * 0.25, v, 0.23, color=c); axs[0].text(i + (j - 1) * 0.25, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
    a = A[A.pathology == n].iloc[0]
    for j, (v, c) in enumerate(((a.acc_path_when_disagree, PATH), (a.acc_MRI_when_disagree, MRI), (a.acc_fusion_when_disagree, FUS))):
        axs[1].bar(i + (j - 1) * 0.25, v, 0.23, color=c); axs[1].text(i + (j - 1) * 0.25, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
for ax, t in zip(axs, ("All patients (n = 34–35)", "Patients where MRI and pathology disagree (n = 16)")):
    ax.set_xticks(range(3)); ax.set_xticklabels(["UNI RF", "CONCH ABMIL", "UNI ABMIL"], fontsize=8.5); ax.set_title(t, fontsize=9.5)
    ax.axhline(0.5, color=INK, ls="--", lw=0.9); ax.set_ylim(0, 0.9); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("Accuracy (top half flagged high risk)")
fig.legend(handles=[Line2D([0], [0], color=c, lw=6) for c in (PATH, MRI, FUS)], labels=["Pathology only", "MRI only", "Fusion (rank average)"],
           frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07))
save(fig, "fig_decision.png")

# ---------- Fig G: by study ----------
B = pd.read_csv(os.path.join(ROOT, "paper_analyses", "results", "by_study.csv"))
d = B[B.pathology == "UNI random forest"]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for i, s in enumerate(("IRB13", "IRB18")):
    e = d[d.study == s].set_index("model")
    for j, (mn, c) in enumerate((("Pathology only", PATH), ("MRI only", MRI), ("Fusion (rank average)", FUS))):
        v = e.loc[mn, "auc"]; ax.bar(i + (j - 1) * 0.25, v, 0.23, color=c); ax.text(i + (j - 1) * 0.25, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5)
ns = d.groupby("study").n.first()
ax.set_xticks([0, 1]); ax.set_xticklabels([f"IRB13-0756 (n = {ns['IRB13']})", f"IRB18-1681 (n = {ns['IRB18']})"])
ax.axhline(0.5, color=INK, ls="--", lw=0.9); ax.set_ylim(0, 0.95); ax.set_ylabel("Out-of-fold AUC"); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([0], [0], color=c, lw=6) for c in (PATH, MRI, FUS)], labels=["Pathology only (UNI RF)", "MRI only", "Fusion (rank average)"],
          frameon=False, fontsize=8.5, loc="upper right")
save(fig, "fig_by_study.png")
print("figures written to", OUT)
