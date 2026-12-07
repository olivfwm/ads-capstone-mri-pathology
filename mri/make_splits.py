import json, os, re, shutil
import pandas as pd

CSV = "/gpfs/data/torcasso-lab/PERSONAL/olivia/shared/patients.csv"
DS = os.path.expanduser("~/nnunet/nnUNet_preprocessed/Dataset001_ProstatempMRI")
RAW = os.path.expanduser("~/nnunet/nnUNet_raw/Dataset001_ProstatempMRI/imagesTr")

d = pd.read_csv(CSV)
print("columns:", d.columns.tolist())
cases = sorted({f.split("_0000")[0] for f in os.listdir(RAW) if f.endswith("_0000.nii.gz")})

def to_case(f):
    m = re.search(r"(irb\d+)_pat(\d+)", str(f))
    return f"Prostate_{m.group(1)}_{m.group(2)}" if m else None

d["case"] = d["mri_file"].map(to_case)
missing = d[~d["case"].isin(cases)]
print("patients in the table but not in the nnU-Net dataset:", len(missing))
if len(missing):
    print(missing[["case", "fold"]].to_string(index=False))
d = d[d["case"].isin(cases)]
print("table patients per fold:", d["fold"].value_counts().sort_index().to_dict())

extra = [c for c in cases if c not in set(d["case"])]
print("dataset cases not in the table (always used for training):", len(extra))

splits = []
for k in range(5):
    val = sorted(d.loc[d["fold"] == k, "case"])
    train = sorted(c for c in cases if c not in set(val))
    assert not set(train) & set(val)
    splits.append({"train": train, "val": val})
    print(f"fold {k}: {len(train)} train, {len(val)} val")

path = os.path.join(DS, "splits_final.json")
if os.path.exists(path) and not os.path.exists(path + ".bak"):
    shutil.copy(path, path + ".bak")
json.dump(splits, open(path, "w"), indent=2)
print("wrote", path)
