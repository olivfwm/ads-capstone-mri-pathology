#!/usr/bin/env python
"""
Contrastive fine-tuning of the trained nnU-Net v2 (MRI) against frozen pathology embeddings.

What changes: the last decoder stages of the trained nnU-Net (fold k checkpoint) + a small
MRI projection head + a small pathology projection head. UNI/CONCH embeddings stay frozen.

Pairs are per patient (pathology is not linked to individual lesions):
    MRI patient vector  = lesion features (last decoder stage, 32-d, averaged inside each
                          radiologist outline), pooled over lesions as [mean, max] -> 64-d
    pathology vector    = fold-k ABMIL v2 patient embedding from ../uni_v2 or ../conch_v2 (frozen), or label-free
                          mean-pooled v2 tile features from make_meanpool_targets.py (--path-dir)
Both inputs are standardized with the fold's training-patient mean/SD before the projection heads.
Loss  = symmetric InfoNCE (learnable temperature, memory bank of all train patients as negatives)
      + pres_weight * KL(original nnU-Net segmentation || fine-tuned segmentation)   (keeps nnU-Net intact)
      + sup_weight  * supervised-contrastive term on GG3+ labels (off by default)
Leakage: fold k trains only on patients whose split is "train" in BOTH the pathology npz and
the MRI embedding CSV of fold k. An inner validation split of those patients drives early stopping.
Test patients are only embedded at the end. Before training, each fold checks that its test patients are
exactly nnU-Net's own validation patients for that fold (fold_k/validation/summary.json); it stops otherwise.
After training, held-out cancer Dice is compared between the original and fine-tuned network.

Directory layout expected (run from anywhere; defaults are relative to this file):
    <root>/contrastive_learning/train_mri_contrastive.py   (this file)
    <root>/uni_v2/emb_fold{k}.npz        (or univ2/)
    <root>/conch_v2/emb_fold{k}.npz
    <root>/MRI_embeddings/mri_emb_lesion_fold{k}.csv      (or mri_embeddings/)
    <root>/Dataset001_ProstatempMRI/imagesTr/              (nnU-Net input images; override with --raw-dir)
    <root>/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres/  (plans.json + fold_0..4; override with --model-dir)

Quick check first (1 fold, 4 patients, 2 epochs, nothing important saved):
    python train_mri_contrastive.py --path-enc uni --folds 0 --smoke
Full run:
    python train_mri_contrastive.py --path-enc uni  --folds 0 1 2 3 4
    python train_mri_contrastive.py --path-enc conch --folds 0 1 2 3 4
"""
import argparse, copy, glob, json, os, random, re, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def log(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + str(msg), flush=True)


def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return paths[0]


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data / model locations (cluster defaults taken from extract_embeddings.py)
    ap.add_argument("--path-enc", choices=["uni", "conch"], required=True, help="which frozen pathology embeddings to align to")
    ap.add_argument("--path-dir", default=None, help="default: <root>/uni_v2 (or univ2) / <root>/conch_v2; or a make_meanpool_targets.py output folder")
    ap.add_argument("--mri-emb-dir", default=first_existing(os.path.join(ROOT, "MRI_embeddings"), os.path.join(ROOT, "mri_embeddings")))
    ap.add_argument("--table", default=first_existing(os.path.join(ROOT, "patients.csv"), "/gpfs/data/torcasso-lab/PERSONAL/olivia/shared/patients.csv"))
    ap.add_argument("--mat-dir", default="/gpfs/data/torcasso-lab/DATA/HM-MRI_and_PATH_MSADS2026/HM-MRI_data")
    ap.add_argument("--raw-dir", default=first_existing(os.path.join(ROOT, "Dataset001_ProstatempMRI", "imagesTr")),
                    help="nnU-Net imagesTr folder with <case>_0000/_0001.nii.gz. Default: <root>/Dataset001_ProstatempMRI/imagesTr")
    ap.add_argument("--model-dir", default=first_existing(os.path.join(ROOT, "nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres")),
                    help="trained nnU-Net folder holding plans.json, dataset.json and fold_0..fold_4/checkpoint_final.pth. "
                         "Default: <root>/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres")
    ap.add_argument("--allow-fold-mismatch", action="store_true",
                    help="continue even if a test patient was in the nnU-Net fold's training set (NOT recommended)")
    ap.add_argument("--dice-drop-warn", type=float, default=0.05,
                    help="warn if fine-tuning lowers held-out cancer Dice by more than this")
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--cache-dir", default=os.path.join(HERE, "cache_mri_preprocessed"))
    ap.add_argument("--out", default=None, help="default: <root>/contrastive_learning/outputs/mri_<enc>")
    # training
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--unfreeze", choices=["none", "last1", "last2", "decoder", "all"], default="last2",
                    help="which nnU-Net parts to update: none (heads only, diagnostic), last 1/2 decoder stages, whole decoder, everything")
    ap.add_argument("--feat-stage", type=int, default=1,
                    help="decoder stage the contrastive features come from, counted from the end: 1 = last (32 ch, "
                         "feeds the segmentation output), 2 = second-to-last (more texture/shape information)")
    ap.add_argument("--lesion-stats", choices=["mean", "meansd"], default="mean",
                    help="how each lesion is summarised: mean of its voxel features, or mean + SD (within-lesion heterogeneity)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4, help="MRI volumes per optimizer step")
    ap.add_argument("--lr-net", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--proj-dim", type=int, default=128)
    ap.add_argument("--tau", type=float, default=0.07, help="initial temperature (learnable unless --fixed-tau)")
    ap.add_argument("--fixed-tau", action="store_true", help="keep the temperature fixed at --tau (stops it shrinking to memorize pairs)")
    ap.add_argument("--proj-hidden", type=int, default=256, help="hidden width of both projection heads; 0 = single linear layer")
    ap.add_argument("--path-proj", choices=["mlp", "identity"], default="mlp",
                    help="identity = pathology side is only standardized (no learned weights); MRI maps into that fixed space "
                         "(use with low-dimensional targets, e.g. make_meanpool_targets.py --pca 16); sets --proj-dim to the target size")
    ap.add_argument("--loss", choices=["infonce", "cosine", "both"], default="infonce",
                    help="cosine = pull each MRI to its own pathology target (no negatives; needs --path-proj identity); both = InfoNCE + cosine")
    ap.add_argument("--cos-weight", type=float, default=1.0, help="weight of the cosine term with --loss both")
    ap.add_argument("--select-metric", choices=["rank", "cos"], default="rank",
                    help="model selection on inner validation: retrieval mean rank, or mean cosine to own target (smoother with few patients)")
    ap.add_argument("--overwrite", action="store_true", help="allow writing into an --out folder that already has results")
    ap.add_argument("--shuffle-pairs", action="store_true",
                    help="control run: within each fold, give every patient another patient's pathology target "
                         "(train and test separately), breaking the true MRI-pathology pairing")
    ap.add_argument("--pres-weight", type=float, default=1.0, help="weight of the keep-segmentation KL term")
    ap.add_argument("--sup-weight", type=float, default=0.0, help="weight of supervised-contrastive term on GG3+ (0 = pure contrastive)")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=10, help="epochs without improvement in inner-val retrieval before stopping")
    ap.add_argument("--min-epochs", type=int, default=10, help="never stop before this many epochs")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true", help="disable bf16 autocast")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline: 4 train patients, 2 epochs")
    a = ap.parse_args(argv)
    if a.path_dir is None:
        a.path_dir = (first_existing(os.path.join(ROOT, "uni_v2"), os.path.join(ROOT, "univ2")) if a.path_enc == "uni"
                      else first_existing(os.path.join(ROOT, "conch_v2"), os.path.join(ROOT, "conchv2")))
    if a.out is None:
        a.out = os.path.join(HERE, "outputs", f"mri_{a.path_enc}" + ("_smoke" if a.smoke else ""))
    if a.smoke:
        a.epochs, a.batch, a.patience = 2, 2, 99
    return a


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- ids / tables
def mat_to_cid(f):
    m = re.search(r"(irb\d+)_pat(\d+)", str(f))
    return f"Prostate_{m.group(1)}_{m.group(2)}" if m else None


def path_to_cid(c):
    # '13-0756-NNN' -> Prostate_irb13_NNN ; 'Hybrid_R01_18-1681-NN' -> Prostate_irb18_0NN
    if c.startswith("13-0756-"):
        return "Prostate_irb13_" + c.split("-")[-1]
    if "18-1681-" in c:
        return "Prostate_irb18_" + c.split("-")[-1].zfill(3)
    return None


def load_table(path):
    d = pd.read_csv(path)
    d["cid"] = d["mri_file"].map(mat_to_cid)
    return d


def load_pathology(path_dir, k, table):
    """fold-k ABMIL patient embeddings -> {cid: (emb, split)} via patients.csv path_folder."""
    z = np.load(os.path.join(path_dir, f"emb_fold{k}.npz"))       # numeric/str arrays only, no pickle
    pf2cid = dict(zip(table.path_folder.astype(str), table.cid))
    out = {}
    for c, e, s in zip(z["cases"], z["emb"], z["split"]):
        cid = pf2cid.get(str(c)) or path_to_cid(str(c))
        if cid is not None:
            out[cid] = (np.asarray(e, np.float32), str(s))
    return out


def load_mri_split(mri_emb_dir, k):
    f = os.path.join(mri_emb_dir, f"mri_emb_lesion_fold{k}.csv")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f, usecols=["cid", "split"])
    return d.groupby("cid").split.first().to_dict()


# ----------------------------------------------------------------------------- MRI preprocessing (nnU-Net v2)
def nnunet_validation_cases(model_dir, k):
    """Patients nnU-Net held out in fold k: read from fold_k/validation/summary.json
    (falls back to splits_final.json if present). Returns a set of case ids or None."""
    sj = os.path.join(model_dir, f"fold_{k}", "validation", "summary.json")
    if os.path.exists(sj):
        s = json.load(open(sj))
        return {re.sub(r"\.nii(\.gz)?$", "", os.path.basename(m["reference_file"])) for m in s.get("metric_per_case", [])}
    sf = os.path.join(model_dir, "splits_final.json")
    if os.path.exists(sf):
        return set(json.load(open(sf))[k]["val"])
    return None


def check_fold_alignment(a, k, train, test):
    """Our fold-k test patients must be nnU-Net fold-k validation patients (never in its training)."""
    nn_val = nnunet_validation_cases(a.model_dir, k)
    if nn_val is None:
        log(f"  fold {k}: no validation/summary.json or splits_final.json found -> fold alignment NOT checked")
        return dict(fold_check="not_checked")
    leak = sorted(c for c in test if c not in nn_val)
    overlap = sorted(c for c in train if c in nn_val)
    if leak:
        msg = (f"fold {k}: {len(leak)} of our test patients were in nnU-Net fold-{k} TRAINING: {leak}. "
               f"Their embeddings would be optimistic.")
        if not a.allow_fold_mismatch:
            raise SystemExit(msg + " Stopping (use --allow-fold-mismatch to override).")
        log("  WARNING " + msg)
    else:
        log(f"  fold {k}: fold check passed - all {len(test)} test patients are nnU-Net fold-{k} validation cases")
    if overlap:
        log(f"  note fold {k}: {len(overlap)} of our training patients were nnU-Net validation cases (harmless): {overlap}")
    return dict(fold_check="leak" if leak else "passed", n_test_in_nnunet_train=len(leak))


def to_list(x):
    return [x] if hasattr(x, "_fieldnames") else list(np.atleast_1d(x))


def make_predictor(a, fold):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                        perform_everything_on_device=(a.device == "cuda"), device=torch.device(a.device),
                        verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    p.initialize_from_trained_model_folder(a.model_dir, use_folds=(fold,), checkpoint_name=a.checkpoint)
    p.network.load_state_dict(p.list_of_parameters[0])            # explicit, works on older nnunetv2 too
    return p


def preprocess_cases(a, cases, pred):
    """Same preprocessing as extract_embeddings.py. Cached once (identical for all folds).
    Returns {cid: dict(data=(C,Z,Y,X) float32, seg=(Z,Y,X) int16 lesion labels 1..n, ids={n: lesion_id})}."""
    import nibabel as nib, scipy.io as sio
    os.makedirs(a.cache_dir, exist_ok=True)
    pp = pred.configuration_manager.preprocessor_class(verbose=False)
    out = {}
    for i, c in enumerate(cases):
        cf = os.path.join(a.cache_dir, f"{c}.npz"); jf = os.path.join(a.cache_dir, f"{c}.json")
        if os.path.exists(cf) and os.path.exists(jf):
            z = np.load(cf); out[c] = dict(data=z["data"], seg=z["seg"], ids={int(k): v for k, v in json.load(open(jf)).items()})
            continue
        _, study, pat = c.split("_")
        mats = glob.glob(f"{a.mat_dir}/{study}_pat{pat}_cons_pt*.mat")
        if not mats:
            log(f"  skip {c}: no .mat file"); continue
        mat = sio.loadmat(mats[0], squeeze_me=True, struct_as_record=False)
        ref = nib.load(f"{a.raw_dir}/{c}_0001.nii.gz")
        lab, ids = np.zeros(ref.shape, np.int16), {}
        for r in to_list(mat["cancers"]):
            m = np.asarray(r.mask_hybrid_cropped) > 0
            if m.shape != lab.shape or not m.any():
                continue
            n = len(ids) + 1
            ids[n] = f"{study}_pat{pat}_c{r.cancer_number}"
            lab[m & (lab == 0)] = n
        if not ids:
            log(f"  skip {c}: no usable cancer outline"); continue
        lf = os.path.join(a.cache_dir, f"{c}_lesions.nii.gz")
        nib.save(nib.Nifti1Image(lab, ref.affine), lf)
        data, seg, _ = pp.run_case([f"{a.raw_dir}/{c}_0000.nii.gz", f"{a.raw_dir}/{c}_0001.nii.gz"], lf,
                                   pred.plans_manager, pred.configuration_manager, pred.dataset_json)
        data = np.asarray(data, np.float32); seg = np.asarray(seg)[0].astype(np.int16)
        np.savez_compressed(cf, data=data, seg=seg); json.dump({str(k): v for k, v in ids.items()}, open(jf, "w"))
        out[c] = dict(data=data, seg=seg, ids=ids)
        log(f"  preprocessed {c} ({i + 1}/{len(cases)}) shape {data.shape}, lesions {len(ids)}")
    return out


# ----------------------------------------------------------------------------- model pieces
class FeatureNet(nn.Module):
    """Wraps the nnU-Net; returns (training features from decoder stage -feat_stage, segmentation logits,
    last-stage features). The last-stage features are always exported so results stay comparable with the originals."""
    def __init__(self, net, feat_stage=1):
        super().__init__()
        self.net = net; self._f = None; self._last = None
        net.decoder.stages[-1].register_forward_hook(lambda m, i, o: setattr(self, "_last", o))
        net.decoder.stages[-feat_stage].register_forward_hook(lambda m, i, o: setattr(self, "_f", o))

    def forward(self, x):
        seg = self.net(x)
        if isinstance(seg, (list, tuple)):
            seg = seg[0]
        return self._f, seg, self._last


def set_trainable(net, mode, feat_stage=1):
    """Unfreeze the decoder stages that FEED the contrastive features (stages after the feature stage get no
    contrastive gradient, so they stay frozen)."""
    for p in net.parameters():
        p.requires_grad = False
    dec = net.decoder
    end = len(dec.stages) - feat_stage + 1                       # stages[:end] lead up to the feature stage
    if mode == "none":
        return []
    if mode == "all":
        mods = [net]
    elif mode == "decoder":
        mods = list(dec.stages[:end]) + list(dec.transpconvs[:end])
    else:
        n = 1 if mode == "last1" else 2
        mods = list(dec.stages[end - n:end]) + list(dec.transpconvs[end - n:end])
    for m in mods:
        for p in m.parameters():
            p.requires_grad = True
    return [p for p in net.parameters() if p.requires_grad]


class Projector(nn.Module):
    """Standardize with fixed training-patient mean/SD (removes the component shared by all patients,
    which otherwise dominates: raw MRI patient vectors have mean pairwise cosine ~0.99), then MLP, then L2-normalize."""
    def __init__(self, d_in, d_out, hidden=256, identity=False):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d_in)); self.register_buffer("sd", torch.ones(d_in))
        self.f = (nn.Identity() if identity                 # fixed space: standardize + L2-normalize only
                  else nn.Linear(d_in, d_out) if hidden <= 0     # linear map: far fewer parameters for ~30 pairs
                  else nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_out)))

    def set_stats(self, X):
        X = X.float()
        self.mu.copy_(X.mean(0)); self.sd.copy_(X.std(0).clamp_min(1e-6))

    def forward(self, x):
        return F.normalize(self.f((x - self.mu) / self.sd), dim=-1)


def pad_multiple(x, mult):
    """x: (B,C,Z,Y,X); pad at the end of each spatial axis to a multiple of mult (per axis)."""
    pads = []
    for size, m in zip(reversed(x.shape[2:]), reversed(mult)):
        pads += [0, (-size) % int(m)]
    return F.pad(x, pads), pads


def stride_multiple(pred):
    cm = pred.configuration_manager
    try:
        k = cm.pool_op_kernel_sizes
    except Exception:
        k = cm.network_arch_init_kwargs["strides"]
    return [int(v) for v in np.prod(np.array(k), axis=0)]


def augment(x, seg, mirror_axes):
    """x: (1,C,Z,Y,X) tensor, seg: (Z,Y,X). Random flips + intensity scale/shift + noise."""
    for ax in mirror_axes:
        if random.random() < 0.5:
            x = torch.flip(x, dims=[ax + 2]); seg = torch.flip(seg, dims=[ax])
    x = x * (1 + 0.1 * (2 * torch.rand(1, x.shape[1], 1, 1, 1, device=x.device) - 1))
    x = x + 0.1 * (2 * torch.rand(1, x.shape[1], 1, 1, 1, device=x.device) - 1)
    x = x + 0.05 * torch.randn_like(x)
    return x, seg


def lesion_vectors(feat, seg, stats="mean"):
    """feat: (1,C,z,y,x) at full or reduced resolution; seg: (Z,Y,X) int lesion labels at full resolution.
    Each lesion's outline is reduced to the feature resolution as a fractional (area) weight map, so lesions are
    never lost at coarser stages. Returns (L, C) [mean] or (L, 2C) [mean, SD], labels, full-res voxel counts."""
    f = feat[0].float()
    ratio = [int(s) // int(t) for s, t in zip(seg.shape, f.shape[1:])]
    vecs, labs, nvox = [], [], []
    for l in torch.unique(seg).tolist():
        if l <= 0:
            continue
        m = (seg == l).float()
        w = m if ratio == [1, 1, 1] else F.avg_pool3d(m[None, None], kernel_size=ratio, stride=ratio)[0, 0]
        ws = w.sum().clamp_min(1e-6)
        mu = (f * w).sum((1, 2, 3)) / ws
        if stats == "meansd":
            sd = ((w * (f - mu[:, None, None, None]) ** 2).sum((1, 2, 3)) / ws + 1e-6).sqrt()
            mu = torch.cat([mu, sd])
        vecs.append(mu); labs.append(int(l)); nvox.append(int(m.sum()))
    return (torch.stack(vecs) if vecs else None), labs, nvox


def patient_vector(les):
    return torch.cat([les.mean(0), les.max(0).values])


# ----------------------------------------------------------------------------- loss
def contrastive_loss(zm_b, idx_b, zp_all, bank, log_tau, y_all=None, sup_w=0.0):
    """zm_b (B,D) fresh MRI projections for train patients idx_b; zp_all (N,D) pathology projections of all
    train patients; bank (N,D) detached MRI projections of all train patients (rows idx_b replaced by zm_b)."""
    tau = log_tau.exp().clamp(0.01, 1.0)
    tgt = torch.as_tensor(idx_b, device=zm_b.device)
    l_m2p = F.cross_entropy(zm_b @ zp_all.T / tau, tgt)
    B = bank.clone(); B[tgt] = zm_b
    l_p2m = F.cross_entropy(zp_all[tgt] @ B.T / tau, tgt)
    loss = 0.5 * (l_m2p + l_p2m)
    if sup_w > 0 and y_all is not None:                          # positives = same GG3+ label
        s = zm_b @ zp_all.T / tau
        pos = (y_all[tgt][:, None] == y_all[None, :]).float()
        sup = -(F.log_softmax(s, 1) * pos).sum(1) / pos.sum(1)
        loss = loss + sup_w * sup.mean()
    return loss, tau.detach()


def kl_preserve(seg_new, seg_ref):
    p = F.softmax(seg_ref.float(), 1)
    return (p * (F.log_softmax(seg_ref.float(), 1) - F.log_softmax(seg_new.float(), 1))).sum(1).mean()


def seg_dice(net_a, net_b, item, dev, mult, amp):
    """Single full-volume pass (no sliding window) with two networks on one preprocessed case.
    Returns Dice(original vs outline), Dice(fine-tuned vs outline), Dice(original vs fine-tuned).
    Absolute values differ slightly from nnU-Net's sliding-window validation; the comparison is what matters."""
    x = torch.from_numpy(item["data"])[None].to(dev)
    gt = torch.from_numpy(item["seg"]).to(dev) > 0
    x, pads = pad_multiple(x, mult)
    gt = F.pad(gt, pads)
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
        outs = []
        for n in (net_a, net_b):
            o = n(x)
            o = o[0] if isinstance(o, (list, tuple)) else o
            outs.append(o.float().argmax(1)[0] == 1)

    def d(p, q):
        s = p.sum() + q.sum()
        return float(2 * (p & q).sum() / s) if s > 0 else 1.0
    return d(outs[0], gt), d(outs[1], gt), d(outs[0], outs[1])


# ----------------------------------------------------------------------------- one fold
def embed(fnet, proj_m, item, dev, mult, amp, stats="mean"):
    """Returns (last-stage 32-d lesion means [comparable export], labels, voxel counts, projection z,
    training-feature lesion vectors)."""
    x = torch.from_numpy(item["data"])[None].to(dev)
    seg = torch.from_numpy(item["seg"]).long().to(dev)
    x, pads = pad_multiple(x, mult)
    seg = F.pad(seg, pads)
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
        feat, _, last = fnet(x)
        les, labs, nvox = lesion_vectors(feat, seg, stats)
        if les is None:
            return None
        les_last, _, _ = lesion_vectors(last, seg, "mean")
        z = proj_m(patient_vector(les)[None].float())[0]
    return les_last.cpu().numpy(), labs, nvox, z.float().cpu().numpy(), les.cpu().numpy()


def raw_patient_vec(fnet, item, dev, mult, amp, stats="mean"):
    """Patient vector [mean, max over lesions] before the projection head (for standardization stats)."""
    x = torch.from_numpy(item["data"])[None].to(dev)
    seg = torch.from_numpy(item["seg"]).long().to(dev)
    x, pads = pad_multiple(x, mult)
    seg = F.pad(seg, pads)
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
        feat, _, _ = fnet(x)
        les, _, _ = lesion_vectors(feat, seg, stats)
    return None if les is None else patient_vector(les).float()


def forward_train(fnet, ref_net, proj_m, item, dev, mult, mirror_axes, amp, pres_w, stats="mean"):
    x = torch.from_numpy(item["data"])[None].to(dev)
    seg = torch.from_numpy(item["seg"]).long().to(dev)
    x, seg = augment(x, seg, mirror_axes)
    x, pads = pad_multiple(x, mult)
    seg = F.pad(seg, pads)
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
        feat, seg_logits, _ = fnet(x)
        les, _, _ = lesion_vectors(feat, seg, stats)
        pres = torch.zeros((), device=dev)
        if pres_w > 0:
            with torch.no_grad():
                ref = ref_net(x)
                ref = ref[0] if isinstance(ref, (list, tuple)) else ref
            pres = kl_preserve(seg_logits, ref)
    if les is None:                                              # lesion lost by augmentation/padding: should not happen
        return None, pres
    return proj_m(patient_vector(les)[None].float())[0], pres


def run_fold(a, k, table, data, pred_factory, dev):
    seed_all(a.seed + k)
    out = os.path.join(a.out, f"fold_{k}"); os.makedirs(out, exist_ok=True)
    amp = (not a.no_amp) and dev.type == "cuda"

    # ---- who is train / test in fold k (read from the embedding files) ----
    path = load_pathology(a.path_dir, k, table)
    if a.shuffle_pairs:                                          # control: break the true pairing, keep everything else
        rs = np.random.default_rng(10_000 + a.seed + k)
        for sp in ("train", "test"):
            cs = sorted(c for c, (e, s) in path.items() if s == sp)
            embs = [path[c][0] for c in cs]; perm = rs.permutation(len(cs))
            path.update({c: (embs[perm[i]], sp) for i, c in enumerate(cs)})
        log(f"  fold {k}: --shuffle-pairs control - pathology targets reassigned at random within train and within test")
    mri_split = load_mri_split(a.mri_emb_dir, k)
    y_of = dict(zip(table.cid, table.target_gg3plus.fillna(-1).astype(int)))
    disagree = [c for c in path if mri_split is not None and c in mri_split and mri_split[c] != path[c][1]]
    if disagree:
        raise SystemExit(f"fold {k}: pathology and MRI splits disagree for {disagree}")
    train = sorted(c for c, (e, s) in path.items() if s == "train" and c in data)
    test = sorted(c for c, (e, s) in path.items() if s == "test" and c in data)
    if a.smoke:
        train = train[:4] + train[-2:]
    rng = np.random.default_rng(a.seed + k)
    by_lab = {}
    for c in train:
        by_lab.setdefault(y_of.get(c, -1), []).append(c)
    val = []
    for lab, cs in by_lab.items():                               # stratified inner validation split
        cs = [str(x) for x in rng.permutation(cs)]; val += cs[:max(1, int(round(a.val_frac * len(cs))))]
    val = sorted(val); tr = sorted(set(train) - set(val))
    log(f"fold {k}: {len(tr)} train / {len(val)} val (inner) / {len(test)} test patients with MRI + {a.path_enc} pathology")

    # leakage check against nnU-Net's own fold split (fold_k/validation/summary.json)
    fold_check = check_fold_alignment(a, k, train, test)

    # ---- models ----
    pred = pred_factory(k)
    net = pred.network.to(dev)
    ref_net = copy.deepcopy(net).eval()
    for p in ref_net.parameters():
        p.requires_grad = False
    net.eval()                                                   # InstanceNorm, no dropout -> eval mode is fine
    fnet = FeatureNet(net, a.feat_stage)
    params_net = set_trainable(net, a.unfreeze, a.feat_stage)
    n_tr = sum(p.numel() for p in params_net)
    with torch.no_grad():
        mult = stride_multiple(pred)
    # standardization stats from TRAINING patients only (original network, before any update); also fixes input size
    V_tr = torch.stack([v for v in (raw_patient_vec(fnet, data[c], dev, mult, amp, a.lesion_stats) for c in tr) if v is not None])
    c_feat = V_tr.shape[1]
    d_path = len(next(iter(path.values()))[0])
    if a.path_proj == "identity":
        if a.proj_dim != d_path:
            log(f"  --path-proj identity: projection size set to the pathology target size {d_path} (was {a.proj_dim})")
        a.proj_dim = d_path
    proj_m = Projector(c_feat, a.proj_dim, a.proj_hidden).to(dev)
    proj_p = Projector(d_path, a.proj_dim, a.proj_hidden, identity=a.path_proj == "identity").to(dev)
    log_tau = nn.Parameter(torch.tensor(np.log(a.tau), dtype=torch.float32, device=dev), requires_grad=not a.fixed_tau)
    groups, max_lrs = [], []
    if params_net:
        groups.append({"params": params_net, "lr": a.lr_net}); max_lrs.append(a.lr_net)
    groups.append({"params": list(proj_m.parameters()) + list(proj_p.parameters()) + [log_tau], "lr": a.lr_head}); max_lrs.append(a.lr_head)
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    steps_per_epoch = int(np.ceil(len(tr) / a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, total_steps=max(1, a.epochs * steps_per_epoch),
                                                pct_start=0.1, anneal_strategy="cos")
    mirror_axes = pred.allowed_mirroring_axes or (0, 1, 2)
    log(f"  nnU-Net trainable params ({a.unfreeze}, feature stage -{a.feat_stage}, lesion stats {a.lesion_stats}): {n_tr:,}; "
        f"patient vector size {c_feat}; pad multiple {mult}; amp {amp}")

    P_tr = torch.tensor(np.stack([path[c][0] for c in tr]), device=dev)
    P_val = torch.tensor(np.stack([path[c][0] for c in val]), device=dev)
    Y_tr = torch.tensor([y_of.get(c, -1) for c in tr], device=dev)
    idx = {c: i for i, c in enumerate(tr)}

    proj_m.set_stats(V_tr); proj_p.set_stats(P_tr)
    Vn = F.normalize(V_tr - V_tr.mean(0), dim=1); Vr = F.normalize(V_tr, dim=1)
    off = ~torch.eye(len(V_tr), dtype=torch.bool, device=dev)
    log(f"  MRI patient vectors: mean pairwise cosine raw {(Vr @ Vr.T)[off].mean().item():.3f} -> "
        f"after standardizing {(Vn @ Vn.T)[off].mean().item():.3f}")

    def refresh_bank():
        with torch.no_grad():
            return torch.tensor(np.stack([embed(fnet, proj_m, data[c], dev, mult, amp, a.lesion_stats)[3] for c in tr]), device=dev)

    def val_metrics():
        with torch.no_grad():
            zm = torch.tensor(np.stack([embed(fnet, proj_m, data[c], dev, mult, amp, a.lesion_stats)[3] for c in val]), device=dev)
            zp = proj_p(P_val); tau = log_tau.exp().clamp(0.01, 1.0)
            s = zm @ zp.T / tau; t = torch.arange(len(val), device=dev)
            loss = 0.5 * (F.cross_entropy(s, t) + F.cross_entropy(s.T, t)).item()
            top1 = (s.argmax(1) == t).float().mean().item()
            rank = ((s > s.diag()[:, None]).sum(1).float() + 1).mean().item()
            cos = (zm * zp).sum(1).mean().item()                # mean cosine to own target
        return loss, top1, rank, cos

    hist, best, best_ep, bad = [], (np.inf, np.inf), -1, 0
    v0 = val_metrics()
    log(f"  epoch 0 (before training): val loss {v0[0]:.4f}, val top-1 {v0[1]:.2f}, val mean rank {v0[2]:.2f}, val cos {v0[3]:.3f} "
        f"(chance: top-1 {1 / len(val):.2f}, rank {(len(val) + 1) / 2:.1f})")
    for ep in range(1, a.epochs + 1):
        t0 = time.time(); bank = refresh_bank()
        order = [str(x) for x in np.random.permutation(tr)]; tot, totp, nb = 0.0, 0.0, 0
        for s0 in range(0, len(order), a.batch):
            b = order[s0:s0 + a.batch]
            zs, ids, pres = [], [], []
            for c in b:
                z, p = forward_train(fnet, ref_net, proj_m, data[c], dev, mult, mirror_axes, amp, a.pres_weight, a.lesion_stats)
                if z is not None:
                    zs.append(z); ids.append(idx[c]); pres.append(p)
            if not zs:
                continue
            zm_b = torch.stack(zs)
            zp_all = proj_p(P_tr)
            l_cos = 1 - (zm_b * zp_all[torch.as_tensor(ids, device=dev)]).sum(1).mean()
            if a.loss == "cosine":
                l_con, tau = l_cos, log_tau.detach().exp()
            else:
                l_con, tau = contrastive_loss(zm_b, ids, zp_all, bank, log_tau, Y_tr, a.sup_weight)
                if a.loss == "both":
                    l_con = l_con + a.cos_weight * l_cos
            l_pres = torch.stack(pres).mean()
            loss = l_con + a.pres_weight * l_pres
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params_net + list(proj_m.parameters()) + list(proj_p.parameters()), 1.0)
            opt.step(); sched.step()
            with torch.no_grad():
                bank[torch.as_tensor(ids, device=dev)] = zm_b.detach().float()
            tot += l_con.item(); totp += l_pres.item(); nb += 1
        vl, vt, vr, vc = val_metrics()
        hist.append(dict(epoch=ep, train_contrastive=tot / max(nb, 1), train_preserve_kl=totp / max(nb, 1),
                         val_loss=vl, val_top1=vt, val_mean_rank=vr, val_cos=vc, tau=log_tau.detach().exp().item(), sec=time.time() - t0))
        pd.DataFrame(hist).to_csv(os.path.join(out, "train_log.csv"), index=False)
        log(f"  epoch {ep}/{a.epochs}: train contrastive {tot / max(nb, 1):.4f} | keep-seg KL {totp / max(nb, 1):.5f} | "
            f"val loss {vl:.4f} | val top-1 {vt:.2f} | val rank {vr:.2f} | val cos {vc:.3f} | tau {log_tau.detach().exp().item():.3f} | {time.time() - t0:.0f}s")
        # model selection on inner validation: lower mean rank (ties: lower val loss), or higher cosine to own target
        key = (vr, vl) if a.select_metric == "rank" else (-vc, vl)
        if key[0] < best[0] - 1e-9 or (abs(key[0] - best[0]) <= 1e-9 and key[1] < best[1] - 1e-4):
            best, best_ep, bad = key, ep, 0
            torch.save(dict(network=net.state_dict(), proj_mri=proj_m.state_dict(), proj_path=proj_p.state_dict(),
                            log_tau=log_tau.detach().cpu(), epoch=ep, args=json.loads(json.dumps(vars(a))), fold=k,
                            train=tr, val=val, test=test), os.path.join(out, "mri_contrastive_best.pt"))
        else:
            bad += 1
            if bad >= a.patience and ep >= a.min_epochs:
                log(f"  early stop at epoch {ep} (best epoch {best_ep})"); break
    if best_ep < 0:
        log("  WARNING: validation never improved over the start; saving the final weights")
        torch.save(dict(network=net.state_dict(), proj_mri=proj_m.state_dict(), proj_path=proj_p.state_dict(),
                        log_tau=log_tau.detach().cpu(), epoch=0, args=json.loads(json.dumps(vars(a))), fold=k, train=tr, val=val, test=test),
                   os.path.join(out, "mri_contrastive_best.pt"))

    # ---- reload best weights; embed every MRI case ----
    ck = torch.load(os.path.join(out, "mri_contrastive_best.pt"), map_location=dev, weights_only=True)
    net.load_state_dict(ck["network"]); proj_m.load_state_dict(ck["proj_mri"]); proj_p.load_state_dict(ck["proj_path"])
    log(f"  embedding all {len(data)} MRI cases with the best weights (epoch {ck['epoch']})")
    fold_of = dict(zip(table.cid, table.fold))
    rows, prow, trows = [], [], []
    for c in sorted(data):
        r = embed(fnet, proj_m, data[c], dev, mult, amp, a.lesion_stats)
        if r is None:
            continue
        les, labs, nvox, z, les_tf = r
        if c in path:
            sp = path[c][1]
        elif mri_split is not None and c in mri_split:
            sp = mri_split[c]
        else:
            sp = "test" if fold_of.get(c) == k else "train"
        for v, l, n, vt in zip(les, labs, nvox, les_tf):
            row = dict(fold_model=k, cid=c, lesion_id=data[c]["ids"].get(l), n_vox=n)
            row.update({f"e{j}": float(v[j]) for j in range(len(v))})
            row.update(fold=fold_of.get(c), split=sp); rows.append(row)
            trow = dict(fold_model=k, cid=c, lesion_id=data[c]["ids"].get(l), n_vox=n)
            trow.update({f"t{j}": float(vt[j]) for j in range(len(vt))})
            trow.update(fold=fold_of.get(c), split=sp); trows.append(trow)
        pr = dict(fold_model=k, cid=c, split=sp, has_pathology=c in path, in_contrastive_train=c in tr, in_inner_val=c in val)
        pr.update({f"z{j}": float(z[j]) for j in range(len(z))}); prow.append(pr)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"mri_emb_lesion_fold{k}.csv"), index=False)
    if a.feat_stage != 1 or a.lesion_stats != "mean":                # the features the contrastive loss actually used
        pd.DataFrame(trows).to_csv(os.path.join(a.out, f"mri_trainfeat_lesion_fold{k}.csv"), index=False)
    pd.DataFrame(prow).to_csv(os.path.join(a.out, f"mri_proj_patient_fold{k}.csv"), index=False)

    # ---- held-out retrieval: does a test patient's MRI find its own pathology? ----
    res = dict(fold=k, n_train=len(tr), n_val=len(val), n_test=len(test), best_epoch=int(ck["epoch"]), **fold_check)

    # ---- segmentation preserved? cancer Dice on held-out patients, original vs fine-tuned ----
    drows = []
    for c in sorted(data):
        if c in test or (fold_of.get(c) == k):
            do, dn, dag = seg_dice(ref_net, net, data[c], dev, mult, amp)
            drows.append(dict(cid=c, dice_original=do, dice_finetuned=dn, dice_orig_vs_ft=dag))
    if drows:
        D = pd.DataFrame(drows); D.to_csv(os.path.join(out, "seg_dice_heldout.csv"), index=False)
        res.update(n_dice=len(D), dice_original=float(D.dice_original.mean()), dice_finetuned=float(D.dice_finetuned.mean()),
                   dice_orig_vs_ft=float(D.dice_orig_vs_ft.mean()))
        drop = res["dice_original"] - res["dice_finetuned"]
        log(f"  held-out cancer Dice (n={len(D)}): original {res['dice_original']:.3f} -> fine-tuned {res['dice_finetuned']:.3f} "
            f"(agreement {res['dice_orig_vs_ft']:.3f})")
        if drop > a.dice_drop_warn:
            log(f"  WARNING fold {k}: segmentation Dice dropped by {drop:.3f}; consider a larger --pres-weight or --unfreeze last1")
    if len(test) >= 2:
        Z = pd.DataFrame(prow).set_index("cid")
        zm = torch.tensor(Z.loc[test, [f"z{j}" for j in range(a.proj_dim)]].values, dtype=torch.float32, device=dev)
        with torch.no_grad():
            zp = proj_p(torch.tensor(np.stack([path[c][0] for c in test]), device=dev))
        S = (zm @ zp.T).cpu().numpy()
        ranks = [(S[i] > S[i, i]).sum() + 1 for i in range(len(test))]
        diag, off = np.diag(S), S[~np.eye(len(test), dtype=bool)]
        res.update(test_top1=float(np.mean(np.array(ranks) == 1)), test_mean_rank=float(np.mean(ranks)),
                   chance_mean_rank=(len(test) + 1) / 2, test_match_sim=float(diag.mean()), test_nonmatch_sim=float(off.mean()))
    json.dump(res, open(os.path.join(out, "test_retrieval.json"), "w"), indent=2)
    log(f"  fold {k} done: {res}")
    del ref_net, net, fnet
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main(argv=None, pred_factory=None, data_override=None):
    a = get_args(argv)
    dev = torch.device(a.device)
    if a.loss == "cosine" and a.path_proj != "identity":
        raise SystemExit("--loss cosine needs --path-proj identity (a learned pathology head would collapse onto the MRI side)")
    if os.path.exists(os.path.join(a.out, "test_retrieval_summary.csv")) and not a.overwrite:
        raise SystemExit(f"{a.out} already has results; pass a new --out (or --overwrite)")
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=2)
    log(f"config: {json.dumps(vars(a))}")
    if dev.type == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    table = load_table(a.table)
    pred_factory = pred_factory or (lambda k: make_predictor(a, k))

    log("step 1/3: preprocessing MRI cases (cached after the first run)")
    if data_override is not None:
        cases = sorted(data_override)
    elif os.path.isdir(a.raw_dir):
        cases = sorted({f.split("_0000")[0] for f in os.listdir(a.raw_dir) if f.endswith("_0000.nii.gz")})
    else:
        raise SystemExit(f"raw image folder not found: {a.raw_dir} (set --raw-dir to .../Dataset001_ProstatempMRI/imagesTr)")
    if not os.path.exists(os.path.join(a.model_dir, "plans.json")):
        raise SystemExit(f"no plans.json in --model-dir {a.model_dir}: point it at the folder that holds fold_0..fold_4")
    missing = [k for k in a.folds if not os.path.exists(os.path.join(a.model_dir, f"fold_{k}", a.checkpoint))]
    if missing and data_override is None:
        raise SystemExit(f"missing {a.checkpoint} for folds {missing} in {a.model_dir}")
    cases = [c for c in cases if c in set(table.cid)]
    if a.smoke and data_override is None:
        keep = set()
        for k in a.folds:
            p = load_pathology(a.path_dir, k, table)
            tr = sorted(c for c, (e, s) in p.items() if s == "train" and c in cases)
            te = sorted(c for c, (e, s) in p.items() if s == "test" and c in cases)
            keep |= set(tr[:4] + tr[-2:] + te[:3])
        cases = sorted(keep)
    data = data_override if data_override is not None else preprocess_cases(a, cases, pred_factory(a.folds[0]))
    log(f"  {len(data)} MRI cases ready")

    log(f"step 2/3: contrastive fine-tuning, folds {a.folds}")
    results = [run_fold(a, k, table, data, pred_factory, dev) for k in a.folds]

    log("step 3/3: summary")
    R = pd.DataFrame(results); R.to_csv(os.path.join(a.out, "test_retrieval_summary.csv"), index=False)
    log("\n" + R.round(3).to_string(index=False))
    log(f"outputs in {a.out}. Next: rerun the MRI heads / late fusion with --mri-emb-dir pointed here.")


if __name__ == "__main__":
    main()
