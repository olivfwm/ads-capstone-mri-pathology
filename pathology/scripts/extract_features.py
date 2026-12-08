#!/usr/bin/env python
"""
Extract foundation model tile embeddings from whole slide images.

For each slide:
  1. Read a low resolution thumbnail and build tissue and ink (blue/green) masks.
  2. Keep tiles that are mostly tissue and do not touch ink (plus a buffer).
  3. Read each kept tile at ~0.5 um/px (128 um field, 256 px) and encode it
     with UNI (1024 dim) or CONCH (512 dim).
  4. Save one .h5 per slide:
        features      (N, D) float16  tile embeddings
        coords        (N, 2) int32    top left x, y of each tile, level 0 pixels
        tissue_mask   thumbnail resolution, uint8
        ink_mask      thumbnail resolution, uint8 (raw ink, for tumor outlines later)
        attrs         slide_id, case_id, model, mpp, tile sizes, thumbnail scale
  5. Save a QC image: thumbnail with kept tiles in green and ink in red.

Usage
  python extract_features.py --model uni --download-only        # login node, once
  python extract_features.py --list-cases                       # see case indices
  python extract_features.py --model uni --cases <case_id> --max-slides 1   # test
  python extract_features.py --model uni --array-index 0        # one case (Slurm array)
"""
import argparse
import math
import os
import re
import sys
import time
import traceback

import cv2
import h5py
import numpy as np
import slideio
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

DATA_DIR = "/gpfs/data/torcasso-lab/DATA/HM-MRI_and_PATH_MSADS2026/Histopathology_data"
OUT_DIR = "/gpfs/data/torcasso-lab/PERSONAL/olivia/features"
DRIVERS = {".vsi": "VSI", ".svs": "SVS", ".tif": "GDAL", ".tiff": "GDAL"}
DEFAULT_EXCLUDE = [] # two cases


# ---------------------------------------------------------------- slides
def norm(name):
    """Canonical case ID, e.g. 'Hybrid_R01_18-1681-XX'. The lab has renamed IRB18 folders with
    a space, hyphen or underscore between 'Hybrid' and 'R01'; all map to underscores."""
    name = re.sub(r"^Hybrid[\s_-]+R01[\s_-]+", "Hybrid_R01_", name.strip())
    return name.replace(" ", "_")


def resolve_case(data_dir, case):
    """Find the actual folder for a case name, ignoring space vs underscore."""
    if os.path.isdir(os.path.join(data_dir, case)):
        return case
    for d in os.listdir(data_dir):
        if norm(d) == norm(case):
            return d
    return case


def list_cases(a):
    if a.cases:
        return [resolve_case(a.data_dir, c) for c in a.cases]
    excl = {norm(c) for c in a.exclude}
    cases = sorted(
        d for d in os.listdir(a.data_dir)
        if os.path.isdir(os.path.join(a.data_dir, d)) and not d.startswith(".")
    )
    return [c for c in cases if norm(c) not in excl]


def list_slides(case_dir):
    """Full resolution slides only: skips Overview images, OME-TIFF copies, JPEGs."""
    out = []
    for name in sorted(os.listdir(case_dir)):
        full = os.path.join(case_dir, name)
        low = name.lower()
        if not os.path.isfile(full) or name.startswith((".", "_")):
            continue
        if "overview" in low or low.endswith(".ome.tif"):
            continue
        if os.path.splitext(low)[1] in DRIVERS:
            out.append(full)
    return out


def transfer_incomplete(path):
    """True if the VSI companion folder still has rsync temp files."""
    stem = os.path.splitext(os.path.basename(path))[0]
    comp = os.path.join(os.path.dirname(path), f"_{stem}_")
    if not os.path.isdir(comp):
        return False
    for _, _, files in os.walk(comp):
        if any(f.startswith(".") and f != ".DS_Store" for f in files):
            return True
    return False


def open_scene(path):
    drv = DRIVERS[os.path.splitext(path.lower())[1]]
    slide = slideio.open_slide(path, drv)
    scenes = [slide.get_scene(i) for i in range(slide.num_scenes)]
    if not scenes:
        raise RuntimeError("no image data found (VSI companion folder missing or incomplete)")
    scene = max(scenes, key=lambda s: s.size[0] * s.size[1])
    return slide, scene


def to_rgb8(img):
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = img[..., :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


# ---------------------------------------------------------------- masks
def build_masks(thumb, thumb_um, a):
    hsv = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)

    def band(lo, hi):
        return (h >= lo) & (h <= hi) & (s >= a.ink_min_sat) & (v >= 40)

    ink = (band(*a.blue_hue) | band(*a.green_hue)).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # H&E tissue is pink/purple: drop near-black scanner borders and any green
    # (scanner fringe or faint green ink), which real tissue never is.
    greenish = (h >= a.green_hue[0]) & (h <= a.green_hue[1]) & (s >= 30)
    tissue = ((s >= a.tissue_min_sat) & (gray <= a.tissue_max_gray)
              & (v >= a.tissue_min_val) & ~greenish).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_CLOSE, k)
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_OPEN, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(tissue, connectivity=8)
    min_px = a.min_blob_mm2 * 1e6 / thumb_um ** 2
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    tissue = keep[lab].astype(np.uint8)
    tissue[ink > 0] = 0

    # Scanner border: dark regions connected to the image edge, plus a buffer
    # (catches the colored fringe next to the black band).
    dark = (v < 60).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    edge_labels = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    big = stats[:, cv2.CC_STAT_AREA] >= a.min_blob_mm2 * 1e6 / thumb_um ** 2
    border = np.isin(lab, [l for l in edge_labels if l != 0 and big[l]]).astype(np.uint8)
    if border.any():
        rb = max(1, math.ceil(a.border_buffer_um / thumb_um))
        border = cv2.dilate(border, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rb + 1, 2 * rb + 1)))
        tissue[border > 0] = 0

    r = max(1, math.ceil(a.ink_buffer_um / thumb_um))
    ink_zone = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return tissue, ink, ink_zone


def select_tiles(W, H, src_px, tissue, ink_zone, ds_x, ds_y, min_tissue):
    coords = []
    for y in range(0, H - src_px + 1, src_px):
        y0, y1 = int(y / ds_y), math.ceil((y + src_px) / ds_y)
        for x in range(0, W - src_px + 1, src_px):
            x0, x1 = int(x / ds_x), math.ceil((x + src_px) / ds_x)
            t = tissue[y0:y1, x0:x1]
            if t.size == 0 or t.mean() < min_tissue:
                continue
            if ink_zone[y0:y1, x0:x1].any():
                continue
            coords.append((x, y))
    return np.array(coords, dtype=np.int32).reshape(-1, 2)


def save_qc(thumb, ink, coords, src_px, ds_x, ds_y, path):
    vis = thumb.copy()
    over = vis.copy()
    for x, y in coords:
        p0 = (int(x / ds_x), int(y / ds_y))
        p1 = (int((x + src_px) / ds_x) - 1, int((y + src_px) / ds_y) - 1)
        cv2.rectangle(over, p0, p1, (0, 200, 0), -1)
    vis = cv2.addWeighted(over, 0.35, vis, 0.65, 0)
    vis[ink > 0] = (255, 0, 0)
    scale = min(1.0, 2500 / max(vis.shape[:2]))
    if scale < 1:
        vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------- model
def load_model(name):
    if name == "uni":
        import timm
        from torchvision import transforms
        model = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True,
                                  init_values=1e-5, dynamic_img_size=True)
        tf = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        fn = model
    elif name == "conch":
        from conch.open_clip_custom import create_model_from_pretrained
        model, tf = create_model_from_pretrained("conch_ViT-B-16", "hf_hub:MahmoodLab/conch")
        fn = lambda x: model.encode_image(x, proj_contrast=False, normalize=False)
    else:
        raise ValueError(name)
    return model.eval(), fn, tf


class TileDataset(Dataset):
    def __init__(self, path, coords, src_px, out_px, transform):
        self.path, self.coords = path, coords
        self.src_px, self.out_px, self.tf = src_px, out_px, transform
        self.slide = self.scene = None  # opened lazily inside each worker

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        if self.scene is None:
            self.slide, self.scene = open_scene(self.path)
        x, y = self.coords[i]
        img = self.scene.read_block((int(x), int(y), self.src_px, self.src_px),
                                    size=(self.out_px, self.out_px))
        return self.tf(Image.fromarray(to_rgb8(img)))


# ---------------------------------------------------------------- main loop
def process_slide(path, case_id, model, fn, tf, device, a):
    slide_id = os.path.splitext(os.path.basename(path))[0]
    out_dir = os.path.join(a.out_dir, a.model, case_id)
    qc_dir = os.path.join(a.out_dir, a.model, "qc")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(qc_dir, exist_ok=True)
    out_h5 = os.path.join(out_dir, f"{slide_id}.h5")

    if os.path.exists(out_h5) and not a.overwrite and not a.qc_only:
        print(f"  skip (exists): {slide_id}")
        return "skipped"
    if transfer_incomplete(path):
        print(f"  skip (transfer still in progress): {slide_id}")
        return "incomplete"

    t0 = time.time()
    slide, scene = open_scene(path)
    W, H = scene.size
    res = scene.resolution[0]
    mpp = res * 1e6 if res and res > 0 else None
    if mpp is None or not (0.1 <= mpp <= 2.0):
        if a.assume_mpp:
            mpp = a.assume_mpp
        else:
            raise RuntimeError(f"implausible resolution metadata ({mpp} um/px); "
                               "rerun this slide with --assume-mpp if the true value is known")

    ds = a.thumb_um / mpp
    thumb = to_rgb8(scene.read_block((0, 0, W, H), size=(round(W / ds), round(H / ds))))
    ds_x, ds_y = W / thumb.shape[1], H / thumb.shape[0]
    thumb_um = ds_x * mpp

    tissue, ink, ink_zone = build_masks(thumb, thumb_um, a)
    src_px = round(a.field_um / mpp)
    coords = select_tiles(W, H, src_px, tissue, ink_zone, ds_x, ds_y, a.min_tissue)
    save_qc(thumb, ink, coords, src_px, ds_x, ds_y, os.path.join(qc_dir, f"{case_id}__{slide_id}.png"))
    print(f"  {slide_id}: {W}x{H} px, {mpp:.4f} um/px, {len(coords)} tiles kept")
    if a.qc_only:
        if len(coords):
            print(f"  rightmost tile ends at x = {coords[:, 0].max() + src_px} (slide width {W})")
        return "qc_only"
    if len(coords) == 0:
        return "empty"

    loader = DataLoader(TileDataset(path, coords, src_px, a.tile_px, tf),
                        batch_size=a.batch_size, num_workers=a.num_workers,
                        pin_memory=device.type == "cuda")
    feats = []
    use_amp = device.type == "cuda"
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for batch in loader:
            feats.append(fn(batch.to(device, non_blocking=True)).float().cpu().numpy())
    feats = np.concatenate(feats).astype(np.float16)

    tmp = out_h5 + ".tmp"
    with h5py.File(tmp, "w") as f:
        f.create_dataset("features", data=feats)
        f.create_dataset("coords", data=coords)
        f.create_dataset("tissue_mask", data=tissue, compression="gzip")
        f.create_dataset("ink_mask", data=ink, compression="gzip")
        f.attrs.update(dict(
            slide_id=slide_id, case_id=case_id, source_path=path, model=a.model,
            mpp=mpp, field_um=a.field_um, tile_px_level0=src_px, tile_px_read=a.tile_px,
            thumb_downsample_x=ds_x, thumb_downsample_y=ds_y,
            ink_buffer_um=a.ink_buffer_um, min_tissue=a.min_tissue,
        ))
    os.replace(tmp, out_h5)
    print(f"  saved {feats.shape} in {time.time() - t0:.0f}s -> {out_h5}")
    return "done"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["uni", "conch"], default="uni")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--cases", nargs="*", help="explicit case folders (overrides --exclude)")
    p.add_argument("--exclude", nargs="*", default=DEFAULT_EXCLUDE)
    p.add_argument("--array-index", type=int,
                   default=int(os.environ["SLURM_ARRAY_TASK_ID"]) if "SLURM_ARRAY_TASK_ID" in os.environ else None)
    p.add_argument("--max-slides", type=int, default=None)
    p.add_argument("--list-cases", action="store_true")
    p.add_argument("--download-only", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--qc-only", action="store_true",
                   help="masks, tile selection and QC image only; no GPU or model needed")
    # tiling
    p.add_argument("--field-um", type=float, default=128.0, help="tile field of view (256 px at 0.5 um/px)")
    p.add_argument("--tile-px", type=int, default=256)
    p.add_argument("--thumb-um", type=float, default=8.0, help="thumbnail resolution for masks")
    p.add_argument("--min-tissue", type=float, default=0.5)
    p.add_argument("--assume-mpp", type=float, default=None)
    # masks (OpenCV HSV: hue 0-180, sat/val 0-255)
    p.add_argument("--tissue-min-sat", type=int, default=20)
    p.add_argument("--tissue-max-gray", type=int, default=230)
    p.add_argument("--tissue-min-val", type=int, default=60, help="drop near-black pixels")
    p.add_argument("--min-blob-mm2", type=float, default=0.05)
    p.add_argument("--border-buffer-um", type=float, default=300.0,
                   help="exclude tissue within this distance of the dark scanner border")
    p.add_argument("--blue-hue", type=int, nargs=2, default=[95, 125])
    p.add_argument("--green-hue", type=int, nargs=2, default=[35, 85])
    p.add_argument("--ink-min-sat", type=int, default=70)
    p.add_argument("--ink-buffer-um", type=float, default=50.0)
    # compute
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int,
                   default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 1))
    a = p.parse_args()

    if a.download_only:
        load_model(a.model)
        print(f"{a.model} weights cached in {os.environ.get('HF_HOME', '~/.cache/huggingface')}")
        return

    cases = list_cases(a)
    if a.list_cases:
        for i, c in enumerate(cases):
            try:
                n_sl = f"{len(list_slides(os.path.join(a.data_dir, c)))} slides"
            except PermissionError:
                n_sl = "PERMISSION DENIED"
            print(i, c, n_sl)
        print(f"\nSlurm array range: 0-{len(cases) - 1}")
        return
    if a.array_index is not None:
        cases = [cases[a.array_index]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.qc_only:
        model = fn = tf = None
    else:
        if device.type == "cpu":
            print("WARNING: no GPU found, running on CPU (slow)")
        model, fn, tf = load_model(a.model)
        model.to(device)

    tally, n = {}, 0
    fail_log = os.path.join(a.out_dir, a.model, "failures.txt")
    for case in cases:
        print(f"\n== {case}")
        try:
            slides = list_slides(os.path.join(a.data_dir, case))
        except PermissionError:
            print(f"  skip (permission denied): {case}")
            tally["no_permission"] = tally.get("no_permission", 0) + 1
            continue
        except FileNotFoundError:
            print(f"  skip (folder not found): {case}")
            tally["not_found"] = tally.get("not_found", 0) + 1
            continue
        for path in slides:
            if a.max_slides and n >= a.max_slides:
                break
            n += 1
            try:
                status = process_slide(path, norm(case), model, fn, tf, device, a)
            except Exception:
                traceback.print_exc()
                status = "failed"
                os.makedirs(os.path.dirname(fail_log), exist_ok=True)
                with open(fail_log, "a") as f:
                    f.write(f"{case}\t{path}\n")
            tally[status] = tally.get(status, 0) + 1
    print("\nSummary:", tally)


if __name__ == "__main__":
    main()
