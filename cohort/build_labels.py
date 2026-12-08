#!/usr/bin/env python
"""
Build clean label tables from the Master Log.

Outputs (in the labels folder):
  tumors.csv    one row per tumor in the MRI cohort
  patients.csv  one row per case, label = highest grade group across its tumors

Grade group (ISUP): 3+3 -> 1, 3+4 -> 2, 4+3 -> 3, 4+4 -> 4, 4+5 / 5+x -> 5
  sig = 1 if grade group >= 2 (clinically significant, at least 3+4)
  tertiary5 = 1 if the note mentions a tertiary 5 pattern
  uncertain = 1 if the note contains "?"
"""
import glob
import os
import re

import pandas as pd

LABELS = "/gpfs/data/torcasso-lab/PERSONAL/olivia/labels"
MRI = "/gpfs/data/torcasso-lab/DATA/HM-MRI_and_PATH_MSADS2026/HM-MRI_data"
PATH = "/gpfs/data/torcasso-lab/DATA/HM-MRI_and_PATH_MSADS2026/Histopathology_data"
# Cases removed on lab advice, one "irb,case" pair per line. Kept on the cluster, not pushed.
EXCL_FILE = f"{LABELS}/exclude_cases.csv"
EXCLUDE = ({tuple(int(v) for v in line.split(",")) for line in open(EXCL_FILE) if line.strip()}
           if os.path.exists(EXCL_FILE) else set())


def grade_group(p, s):
    if p is None:
        return None
    if p + s <= 6:
        return 1
    if (p, s) == (3, 4):
        return 2
    if (p, s) == (4, 3):
        return 3
    if p + s == 8:
        return 4
    return 5


def parse(raw):
    text = str(raw).strip()
    m = re.search(r"(\d)\s*\+\s*(\d)", text)
    p, s = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    after = text[m.end():] if m else ""
    tert = int("5" in after.replace(")", " "))
    return p, s, tert, int("?" in text), text


def mri_file(irb, case):
    hits = glob.glob(f"{MRI}/irb{irb}_pat{case:03d}_cons_pt*.mat")
    return os.path.basename(hits[0]) if hits else None


def path_folder(irb, case):
    name = f"13-0756-{case}" if irb == 13 else f"Hybrid_R01_18-1681-{case:02d}"
    return name if os.path.isdir(f"{PATH}/{name}") else None


m = pd.read_excel(f"{LABELS}/Master_Log_IRB1318.xlsx")
m = m.rename(columns={"IRB #": "irb", "Case #": "case", "Cancer #": "cancer",
                      "Cancer Location": "location", "Gleason Score": "gleason_raw"})
m = m.dropna(subset=["irb", "case", "cancer"])
m[["irb", "case", "cancer"]] = m[["irb", "case", "cancer"]].astype(int)

parsed = m["gleason_raw"].apply(parse)
m["primary"] = [x[0] for x in parsed]
m["secondary"] = [x[1] for x in parsed]
m["tertiary5"] = [x[2] for x in parsed]
m["uncertain"] = [x[3] for x in parsed]
m["gleason_raw"] = [x[4] for x in parsed]
m["grade_group"] = [grade_group(p, s) for p, s in zip(m["primary"], m["secondary"])]
m["sig"] = (m["grade_group"] >= 2).astype("Int64")

m["mri_file"] = [mri_file(i, c) for i, c in zip(m["irb"], m["case"])]
m["path_folder"] = [path_folder(i, c) for i, c in zip(m["irb"], m["case"])]
m["excluded"] = [int((i, c) in EXCLUDE) for i, c in zip(m["irb"], m["case"])]

tumors = m[m["mri_file"].notna()].copy()
cols = ["irb", "case", "cancer", "location", "gleason_raw", "primary", "secondary",
        "tertiary5", "uncertain", "grade_group", "sig", "mri_file", "path_folder", "excluded"]
tumors = tumors[cols].sort_values(["irb", "case", "cancer"])
tumors.to_csv(f"{LABELS}/tumors.csv", index=False)

patients = (tumors.groupby(["irb", "case"])
            .agg(n_tumors=("cancer", "size"),
                 max_grade_group=("grade_group", "max"),
                 any_tertiary5=("tertiary5", "max"),
                 any_uncertain=("uncertain", "max"),
                 mri_file=("mri_file", "first"),
                 path_folder=("path_folder", "first"),
                 excluded=("excluded", "max"))
            .reset_index())
patients["sig"] = (patients["max_grade_group"] >= 2).astype(int)
# Binary target: worst tumor 4+3 or worse (grade group >= 3) vs 3+4
patients["target_gg3plus"] = (patients["max_grade_group"] >= 3).astype(int)
patients["usable"] = ((patients["excluded"] == 0) & patients["path_folder"].notna()).astype(int)

# Patient-level folds, stratified by max grade group, fixed seed so every layer matches.
N_FOLDS, SEED = 5, 2026
patients["fold"] = -1
usable = patients[patients["usable"] == 1].sample(frac=1, random_state=SEED)
k = 0
for _, grp in usable.sort_values("max_grade_group", kind="stable").groupby("max_grade_group"):
    for idx in grp.index:
        patients.loc[idx, "fold"] = k % N_FOLDS
        k += 1
patients.to_csv(f"{LABELS}/patients.csv", index=False)

# ---- summary
unparsed = m[m["grade_group"].isna()]
print(f"Master Log tumors: {len(m)} | in MRI cohort: {len(tumors)} | cases: {len(patients)}")
print(f"Unparsed Gleason strings: {len(unparsed)}", unparsed["gleason_raw"].tolist() if len(unparsed) else "")
mri_cases = len(glob.glob(f"{MRI}/*.mat"))
print(f"MRI files: {mri_cases} | MRI cases with Master Log rows: {len(patients)}")
print(f"Cases without a pathology folder: {patients['path_folder'].isna().sum()}")
print("\nTumor grade groups:\n", tumors["grade_group"].value_counts().sort_index().to_string())
kept = patients[patients["excluded"] == 0]
print("\nPatient max grade group (excluding removed cases):\n",
      kept["max_grade_group"].value_counts().sort_index().to_string())
u = patients[patients["usable"] == 1]
print(f"\nUsable patients (not excluded, has pathology): {len(u)}")
print("Target (1 = worst tumor 4+3 or worse):\n", u["target_gg3plus"].value_counts().sort_index().to_string())
print("\nTarget by fold:\n", pd.crosstab(u["fold"], u["target_gg3plus"]).to_string())
