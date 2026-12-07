"""
MRI lesion embeddings from the trained nnU-Net folds.

For fold k: load fold k's model, run every patient through it, read the last decoder stage
(32 features per voxel), and average those features inside each cancer outline.
Outputs, per fold: lesion-level CSV and a patient-level .npz (cases, emb, split).

Test first (CPU, one case, nothing saved):
    python extract_embeddings.py --test --device cpu
"""
import argparse, glob, os, re
import numpy as np, pandas as pd, nibabel as nib, scipy.io as sio, torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

ap = argparse.ArgumentParser()
ap.add_argument("--mat-dir", default="/gpfs/data/torcasso-lab/DATA/HM-MRI_and_PATH_MSADS2026/HM-MRI_data")
ap.add_argument("--table", default="/gpfs/data/torcasso-lab/PERSONAL/olivia/shared/patients.csv")
ap.add_argument("--model-dir", default="/scratch/mahimagoyal/nnunet_results/Dataset001_ProstatempMRI/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres")
ap.add_argument("--out", default=os.path.expanduser("~/mri_out/embeddings"))
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--test", action="store_true")
args = ap.parse_args()

RAW = os.path.expanduser("~/nnunet/nnUNet_raw/Dataset001_ProstatempMRI/imagesTr")
LES = os.path.expanduser("~/nnunet/lesion_labels")
os.makedirs(LES, exist_ok=True); os.makedirs(args.out, exist_ok=True)
cases = sorted({f.split("_0000")[0] for f in os.listdir(RAW) if f.endswith("_0000.nii.gz")})

def to_list(x): return [x] if hasattr(x, "_fieldnames") else list(np.atleast_1d(x))

def to_case(f):
    m = re.search(r"(irb\d+)_pat(\d+)", str(f))
    return f"Prostate_{m.group(1)}_{m.group(2)}" if m else None

def make_lesion_labels(case):
    """Label volume on the ADC grid: 1..n = cancer outlines. Returns {n: lesion_id}."""
    _, study, pat = case.split("_")
    mat = sio.loadmat(glob.glob(f"{args.mat_dir}/{study}_pat{pat}_cons_pt*.mat")[0],
                      squeeze_me=True, struct_as_record=False)
    ref = nib.load(f"{RAW}/{case}_0001.nii.gz")
    lab, ids = np.zeros(ref.shape, np.int16), {}
    for r in to_list(mat["cancers"]):
        m = np.asarray(r.mask_hybrid_cropped) > 0
        if m.shape != lab.shape or not m.any(): continue
        n = len(ids) + 1
        ids[n] = f"{study}_pat{pat}_c{r.cancer_number}"
        lab[m & (lab == 0)] = n
    nib.save(nib.Nifti1Image(lab, ref.affine), f"{LES}/{case}.nii.gz")
    return ids

def make_predictor(fold):
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                        perform_everything_on_device=(args.device == "cuda"),
                        device=torch.device(args.device), verbose=False,
                        verbose_preprocessing=False, allow_tqdm=False)
    p.initialize_from_trained_model_folder(args.model_dir, use_folds=(fold,),
                                           checkpoint_name="checkpoint_final.pth")
    return p

def lesion_embeddings(pred, data, seg):
    net = pred.network.to(args.device).eval()
    store = {}
    h = net.decoder.stages[-1].register_forward_hook(lambda m, i, o: store.__setitem__("f", o))
    x = torch.from_numpy(np.asarray(data)).float()[None]
    _, _, Z, Y, X = x.shape
    pad = [0, (-X) % 16, 0, (-Y) % 16, 0, (-Z) % 4]       # network strides need these multiples
    x = torch.nn.functional.pad(x, pad)
    with torch.no_grad():
        net(x.to(args.device))
    h.remove()
    f = store["f"][0].float().cpu().numpy()                # (channels, Z, Y, X) at full resolution
    s = np.pad(np.asarray(seg)[0], ((0, pad[5]), (0, pad[3]), (0, pad[1])))
    out = {}
    for l in np.unique(s):
        if l <= 0: continue
        m = s == l
        out[int(l)] = (f[:, m].mean(1), int(m.sum()))
    return out, f.shape

d = pd.read_csv(args.table)
d["cid"] = d["mri_file"].map(to_case)
d = d[d["cid"].isin(cases)].reset_index(drop=True)
todo = [d["cid"].iloc[0]] if args.test else sorted(d["cid"])
# dataset cases that are not in Olivia's table are skipped here (nothing to join to)

pred0 = make_predictor(0)
pp = pred0.configuration_manager.preprocessor_class(verbose=False)
prep, lesion_ids = {}, {}
for c in todo:
    lesion_ids[c] = make_lesion_labels(c)
    data, seg, _ = pp.run_case([f"{RAW}/{c}_0000.nii.gz", f"{RAW}/{c}_0001.nii.gz"],
                               f"{LES}/{c}.nii.gz", pred0.plans_manager,
                               pred0.configuration_manager, pred0.dataset_json)
    prep[c] = (data, seg)
    print("preprocessed", c, np.asarray(data).shape, "lesions:", len(lesion_ids[c]), flush=True)

rows = []
for k in ([0] if args.test else range(5)):
    pred = pred0 if k == 0 else make_predictor(k)
    for c in todo:
        emb, fshape = lesion_embeddings(pred, *prep[c])
        missing = set(lesion_ids[c]) - set(emb)
        if missing: print(f"  fold {k} {c}: lesions lost in resampling: {sorted(missing)}")
        for l, (v, n) in emb.items():
            row = dict(fold_model=k, cid=c, lesion_id=lesion_ids[c].get(l), n_vox=n)
            row.update({f"e{j}": float(v[j]) for j in range(len(v))})
            rows.append(row)
    print(f"fold {k} done", flush=True)
    if args.test:
        print("feature map shape:", fshape, "| lesion vectors:", len(rows))
        print(pd.DataFrame(rows).iloc[:, :9].round(3).to_string())
        raise SystemExit

L = pd.DataFrame(rows).merge(d[["cid", "fold", "path_folder"]], on="cid")
L["split"] = np.where(L["fold"] == L["fold_model"], "test", "train")
ecols = [c for c in L.columns if re.fullmatch(r"e\d+", c)]
for k in range(5):
    Lk = L[L.fold_model == k]
    Lk.drop(columns=["path_folder"]).to_csv(f"{args.out}/mri_emb_lesion_fold{k}.csv", index=False)
    P = Lk.groupby(["cid", "path_folder", "split"], as_index=False)[ecols].mean()
    np.savez(f"{args.out}/emb_fold{k}.npz", cases=P["path_folder"].values, case_id=P["cid"].values,
             emb=P[ecols].values.astype(np.float32), split=P["split"].values)
    print(f"fold {k}: {len(Lk)} lesions, {len(P)} patients")
