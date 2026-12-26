"""
================================================================================
CELL 1 (01_train_eeg_foundation.py): ZERO-LEAKAGE MORLET-CONFORMER-GRL
                                     + DIRECT IP-ADAPTER CLIP-H ALIGNMENT
================================================================================
FromEEgTo3DImage — Minimal 2-Cell Pipeline (Cell 1 of 2):
  Replaces the slow 8-hour Stage-1 + ControlNet training from the old 4-cell
  pipeline with a unified ~10-minute Frequency-Aware EEG Foundation Aligner:
    1) Zero-Leakage Splits: Strict image-disjoint, session-disjoint, or LOSO
       (never merges val images into train!).
    2) Train-Set Channel Standardization + Optional Common-Mode Flash Subtraction.
    3) 5-Band Differentiable Morlet Filterbank (Theta..High-Gamma) +
       15x11 Anatomical Scalp Grid + Squeeze-and-Excitation Spatial Mixer.
    4) 4-Layer Macaron Conformer + Gradient Reversal Layer (GRL) Subject Head.
    5) Direct Alignment to OpenCLIP ViT-H/14 (1024-D, `h94/IP-Adapter` native
       embedding space!) via InfoNCE + Cosine + SupCon + Cross-Entropy.
       -> Enables 1-Step Diffusion in Cell 2 with ZERO Ridge regression or
          ControlNet fine-tuning!

HOW TO RUN ON KAGGLE (CELL 1 OF 2):
  Paste this entire file into Kaggle Cell 1 (or `%run .../01_train_eeg_foundation.py`).
  Requires GPU (T4 / P100). Internet optional (offline synthetic CLIP fallback).

SAVES TO WORK_ROOT (/kaggle/working/FromEEgTo3DImage_Runs):
  - best_eeg_foundation.pt         (Encoder + Class & CLIP-H Heads + Test Cache)
  - eeg_classification_metrics.csv (Single-Trial, Pooled, 2/10/40-way, R@1/R@5, Per-Subject)
  - eeg_classification_summary.json
================================================================================
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import gc
import glob
import json
import time
import math
import random
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
class Cfg1:
    SEED = int(os.environ.get("EEG3D_SEED", 42))
    RUN_MODE = os.environ.get("EEG3D_MODE", "full").lower()  # "full", "fast", "smoke"

    # Scientific protocol options
    SPLIT_MODE = os.environ.get("EEG3D_SPLIT", "image_disjoint").lower()  # "image_disjoint", "session_disjoint", "loso"
    TEST_SUBJECT = int(os.environ.get("EEG3D_LOSO_SUBJ", 6))              # Only used if SPLIT_MODE == "loso"
    SUBJECT_MODE = os.environ.get("EEG3D_SUBJ_MODE", "invariant").lower() # "invariant" (GRL) or "conditioned"
    NORM_MODE = os.environ.get("EEG3D_NORM", "train_set").lower()         # "train_set" or "per_trial"
    FLASH_SUBTRACT = os.environ.get("EEG3D_FLASH_SUB", "1") == "1"        # Orthogonal global visual-onset subtraction

    # Paths
    DATA_ROOT = "/kaggle/input/datasets/evolutionaw/eegcvpr40/data"
    IMAGE_DIR = "/kaggle/input/competitions/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/train"
    WORK_ROOT = (
        "/kaggle/working/FromEEgTo3DImage_Runs"
        if os.path.exists("/kaggle/working")
        else os.path.abspath("./FromEEgTo3DImage_Runs")
    )

    # Architecture & Training
    TARGET_LEN = 440
    N_CH = 128
    EMBED_DIM = 384 if RUN_MODE == "smoke" else 512
    CONFORMER_LAYERS = 2 if RUN_MODE == "smoke" else 4
    N_HEADS = 8
    DROPOUT = 0.15
    CLIP_DIM = 1024  # Exact projection_dim of h94/IP-Adapter models/image_encoder (OpenCLIP ViT-H/14)

    EPOCHS = int(os.environ.get("EEG3D_EPOCHS", 2 if RUN_MODE == "smoke" else (30 if RUN_MODE == "fast" else 55)))
    BATCH_IMAGES = 16 if RUN_MODE == "smoke" else 48
    STEPS_PER_EPOCH = 6 if RUN_MODE == "smoke" else (25 if RUN_MODE == "fast" else 45)
    POOL_K_MAX = 6
    LR = 3e-4
    WEIGHT_DECAY = 0.04
    WARMUP_EPOCHS = 1 if RUN_MODE == "smoke" else 4
    INFONCE_TAU = 0.07
    SUPCON_TAU = 0.10


CFG = Cfg1()
os.makedirs(CFG.WORK_ROOT, exist_ok=True)
CKPT_PATH = os.path.join(CFG.WORK_ROOT, "best_eeg_foundation.pt")
CLIP_CACHE_PATH = os.path.join(CFG.WORK_ROOT, "clipH_image_embeds.pt")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


seed_everything(CFG.SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 7


def make_grad_scaler():
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=USE_AMP)
    return torch.cuda.amp.GradScaler(enabled=USE_AMP)


def amp_autocast():
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP)
    return torch.cuda.amp.autocast(enabled=USE_AMP)


print("=" * 80)
print(" CELL 1 (01_train_eeg_foundation.py): MORLET-CONFORMER-GRL + CLIP-H ALIGNER")
print("=" * 80)
print(f"[✓] Mode         : {CFG.RUN_MODE} | Split={CFG.SPLIT_MODE} | Subj={CFG.SUBJECT_MODE} | Norm={CFG.NORM_MODE}")
print(f"[✓] Device       : {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'}) | AMP={USE_AMP}")
print(f"[✓] Work Root    : {CFG.WORK_ROOT}")
print("-" * 80, flush=True)


# ==============================================================================
# 2. ZERO-LEAKAGE EEGCVPR40 LOADER (+ STRUCTURED SYNTHETIC DRY-RUN FALLBACK)
# ==============================================================================
HUMAN_NAMES = {
    "n01614925": "bald eagle", "n01910747": "jellyfish", "n02085936": "Maltese dog",
    "n02106662": "German shepherd", "n02123045": "tabby cat", "n02124075": "Egyptian cat",
    "n02127052": "lynx", "n02165456": "sorrel horse", "n02389026": "horse",
    "n02391049": "zebra", "n02410509": "bison", "n02437312": "camel",
    "n02492035": "capuchin monkey", "n02504458": "African elephant", "n02510455": "giant panda",
    "n02607072": "airliner", "n02690373": "airship", "n02906734": "broom",
    "n02951358": "canoe", "n02958343": "car wheel", "n02979186": "cassette player",
    "n02992529": "mobile phone", "n03001847": "camera", "n03047690": "keyboard",
    "n03063599": "coffee mug", "n03085013": "convertible car", "n03100240": "convertible coupe",
    "n03146219": "cradle", "n03179701": "desk table", "n03180011": "desktop computer",
    "n03197337": "digital watch", "n03272010": "electric guitar", "n03272562": "locomotive",
    "n03291876": "espresso maker", "n03297495": "espresso maker", "n03376595": "folding chair",
    "n03445777": "golf ball", "n03452741": "grand piano", "n03478564": "grand piano",
    "n03584829": "iron", "n03590841": "jack-o-lantern", "n03594734": "iron",
    "n03706229": "mailbag", "n03709823": "mailbag", "n03761084": "microwave oven",
    "n03773504": "missile", "n03775071": "mitten", "n03792782": "mountain bike",
    "n03792972": "mountain tent", "n03877472": "pajamas", "n03877845": "parachute",
    "n03888257": "parachute", "n03938244": "pillow", "n03950228": "plastic bag",
    "n03982430": "pool table", "n04044716": "radio telescope", "n04069434": "camera",
    "n04086273": "revolver", "n04118776": "revolver", "n04120489": "running shoe",
    "n04200800": "running shoe", "n04254680": "soccer ball", "n04487081": "trolleybus",
    "n04548280": "wall clock", "n07753592": "banana", "n07873807": "pizza",
    "n11939491": "daisy flower", "n13054560": "mushroom",
}


def find_eeg_and_split_files():
    """Finds EEGCVPR40 .pth files immediately without walking ImageNet's 1.2M images."""
    direct_roots = [
        CFG.DATA_ROOT,
        "/kaggle/input/datasets/evolutionaw/eegcvpr40/data",
        "/kaggle/input/datasets/evolutionaw/eegcvpr40",
        "/kaggle/input/eegcvpr40/data",
        "/kaggle/input/eegcvpr40",
        "./data",
        "../data",
        ".",
    ]
    pths = []
    for r in direct_roots:
        if os.path.exists(r):
            pths = glob.glob(os.path.join(r, "**", "*.pth"), recursive=True)
            eeg_cands = [p for p in pths if "split" not in os.path.basename(p).lower() and os.path.getsize(p) > 50 * 1024 * 1024]
            if eeg_cands:
                break

    # Shallow BFS fallback up to depth 4 (skipping giant ImageNet directories)
    if not pths and os.path.exists("/kaggle/input"):
        queue = [("/kaggle/input", 0)]
        while queue:
            cur, depth = queue.pop(0)
            try:
                for e in os.scandir(cur):
                    low = e.name.lower()
                    if e.is_file() and low.endswith(".pth"):
                        pths.append(e.path)
                    elif e.is_dir() and depth < 4 and "imagenet" not in low and "cls-loc" not in low and not (e.name.startswith("n0") and len(e.name) == 9):
                        queue.append((e.path, depth + 1))
            except Exception:
                continue

    if not pths:
        return None, None
    bn = os.path.basename
    eeg_cands = [p for p in pths if "split" not in bn(p).lower() and os.path.getsize(p) > 50 * 1024 * 1024]
    if not eeg_cands:
        return None, None
    eeg_file = max(eeg_cands, key=os.path.getsize)
    split_cands = sorted([p for p in pths if "split" in bn(p).lower()], key=lambda p: "all" not in bn(p).lower())
    split_file = split_cands[0] if split_cands else None
    return eeg_file, split_file


def find_imagenet_train_root():
    """Finds ImageNet train root in <1s without walking 1.28M files."""
    candidates = [
        CFG.IMAGE_DIR,
        "/kaggle/input/competitions/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/train",
        "/kaggle/input/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/train",
        "/kaggle/input/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/val",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    # Shallow BFS up to depth 5 looking for synset folders like n02106662
    if os.path.exists("/kaggle/input"):
        queue = [("/kaggle/input", 0)]
        while queue:
            cur, depth = queue.pop(0)
            try:
                entries = [e for e in os.scandir(cur) if e.is_dir()]
            except Exception:
                continue
            names_here = {e.name for e in entries}
            if any(n.startswith("n0") and len(n) == 9 for n in names_here):
                return cur
            if depth < 5:
                for e in entries:
                    queue.append((e.path, depth + 1))
    return None


def resolve_image_paths_fast(uniq_ids, names):
    """Resolves ImageNet image paths in O(1) per image using synset subfolders."""
    im_root = find_imagenet_train_root()
    img_paths = {}
    if im_root is None:
        return {u: None for u in uniq_ids}
    print(f"[✓] ImageNet Root : {im_root}", flush=True)
    for u in uniq_ids:
        nm = names[u]
        syn = nm.split("_")[0]
        found = None
        for ext in (".JPEG", ".jpg", ".jpeg", ".png"):
            p1 = os.path.join(im_root, syn, nm + ext)
            if os.path.exists(p1):
                found = p1
                break
            p2 = os.path.join(im_root, nm + ext)
            if os.path.exists(p2):
                found = p2
                break
        img_paths[u] = found
    return img_paths


def load_eeg_dataset():
    print("[Data 1/4] Locating EEGCVPR40 .pth files...", flush=True)
    eeg_file, split_file = find_eeg_and_split_files()
    if eeg_file is None:
        print("[!] EEGCVPR40 .pth not found — generating structured synthetic EEG benchmark for dry-run.", flush=True)
        return generate_synthetic_eeg_benchmark()

    print(f"[✓] EEG Data File : {eeg_file}", flush=True)
    print(f"[✓] Split File    : {split_file}", flush=True)
    print("[Data 2/4] Loading EEG tensors into RAM...", flush=True)
    raw = torch.load(eeg_file, map_location="cpu", weights_only=False)
    names = raw["images"]
    records = raw["dataset"]

    X_list, orig_idx, img_ids, subjs = [], [], [], []
    for oi, it in enumerate(records):
        e = torch.as_tensor(it["eeg"]).float()
        if e.shape[0] != 128 and e.shape[1] == 128:
            e = e.t()
        if not (450 <= e.shape[1] <= 600):
            continue
        X_list.append(e[:, 20:460].contiguous())
        orig_idx.append(oi)
        img_ids.append(int(it["image"]))
        subjs.append(int(it["subject"]))
    del raw, records

    X = torch.stack(X_list)
    O = np.array(orig_idx, dtype=np.int64)
    IMG = np.array(img_ids, dtype=np.int64)
    SUB = np.array(subjs, dtype=np.int64)

    print("[Data 3/4] Resolving ImageNet ground-truth image paths...", flush=True)
    uniq_raw = sorted(set(IMG.tolist()))
    img_paths = resolve_image_paths_fast(uniq_raw, names)
    has_real_imgs = sum(1 for v in img_paths.values() if v is not None) > 0
    print(f"[Data 4/4] Assigning '{CFG.SPLIT_MODE}' split ({len(uniq_raw)} unique images)...", flush=True)

    rows_by_img = defaultdict(list)
    for r, im in enumerate(IMG):
        rows_by_img[int(im)].append(r)

    if CFG.SPLIT_MODE == "loso":
        te = np.array([r for r, s in enumerate(SUB) if int(s) == CFG.TEST_SUBJECT], dtype=np.int64)
        rem_imgs = sorted({int(IMG[r]) for r in range(len(IMG)) if int(SUB[r]) != CFG.TEST_SUBJECT})
        rng = np.random.RandomState(CFG.SEED); rng.shuffle(rem_imgs)
        n_tr_im = int(0.85 * len(rem_imgs))
        tr_im_set, va_im_set = set(rem_imgs[:n_tr_im]), set(rem_imgs[n_tr_im:])
        tr = np.array([r for r in range(len(IMG)) if int(SUB[r]) != CFG.TEST_SUBJECT and int(IMG[r]) in tr_im_set], dtype=np.int64)
        va = np.array([r for r in range(len(IMG)) if int(SUB[r]) != CFG.TEST_SUBJECT and int(IMG[r]) in va_im_set], dtype=np.int64)
    elif CFG.SPLIT_MODE == "session_disjoint":
        order = np.argsort(O)
        n = len(order)
        tr = order[: int(0.70 * n)]
        va = order[int(0.70 * n) : int(0.85 * n)]
        te = order[int(0.85 * n) :]
    elif split_file is not None:
        sp = torch.load(split_file, map_location="cpu", weights_only=False)["splits"][0]
        row_of = {int(o): r for r, o in enumerate(O)}
        # STRICT official split — NEVER merges val into train!
        tr = np.array([row_of[int(i)] for i in sp["train"] if int(i) in row_of], dtype=np.int64)
        va = np.array([row_of[int(i)] for i in sp["val"] if int(i) in row_of], dtype=np.int64)
        te = np.array([row_of[int(i)] for i in sp["test"] if int(i) in row_of], dtype=np.int64)
    else:
        ims = np.array(sorted(rows_by_img.keys()))
        rng = np.random.RandomState(CFG.SEED); rng.shuffle(ims)
        a, b = int(0.70 * len(ims)), int(0.85 * len(ims))
        tr = np.array([r for im in ims[:a] for r in rows_by_img[int(im)]], dtype=np.int64)
        va = np.array([r for im in ims[a:b] for r in rows_by_img[int(im)]], dtype=np.int64)
        te = np.array([r for im in ims[b:] for r in rows_by_img[int(im)]], dtype=np.int64)

    return X, O, IMG, SUB, names, img_paths, has_real_imgs, tr, va, te, False


def generate_synthetic_eeg_benchmark():
    """Structured synthetic 40-class dataset with spatial-spectral prototypes (dry-run only)."""
    n_classes = 40
    n_tr_imgs, n_va_imgs, n_te_imgs = 120, 40, 40
    tot_imgs = n_tr_imgs + n_va_imgs + n_te_imgs
    syn_keys = sorted(list(HUMAN_NAMES.keys()))[:n_classes]
    names = [f"{syn_keys[i % n_classes]}_{i:04d}" for i in range(tot_imgs)]

    rng = np.random.RandomState(CFG.SEED)
    class_templates = rng.randn(n_classes, 128, CFG.TARGET_LEN).astype(np.float32) * 0.45
    t = np.linspace(0, 0.44, CFG.TARGET_LEN, dtype=np.float32)
    for c in range(n_classes):
        freq = 12.0 + 1.8 * c
        occ_ch = [95, 124, 125, 126, 127, 27 + (c % 5)]
        class_templates[c, occ_ch, :] += 1.4 * np.sin(2 * math.pi * freq * t + c * 0.3)

    X_l, O_l, IMG_l, SUB_l = [], [], [], []
    tr, va, te = [], [], []
    idx = 0
    for im in range(tot_imgs):
        c = im % n_classes
        n_s = 3 if CFG.RUN_MODE == "smoke" else 6
        for s in range(n_s):
            subj_bias = 0.25 * math.sin(s + 1.0)
            sig = class_templates[c] + rng.randn(128, CFG.TARGET_LEN).astype(np.float32) * 0.65 + subj_bias
            X_l.append(torch.from_numpy(sig))
            O_l.append(idx); IMG_l.append(im); SUB_l.append(s + 1)
            if im < n_tr_imgs:
                tr.append(idx)
            elif im < n_tr_imgs + n_va_imgs:
                va.append(idx)
            else:
                te.append(idx)
            idx += 1

    img_paths = {im: None for im in range(tot_imgs)}
    return (
        torch.stack(X_l), np.array(O_l), np.array(IMG_l), np.array(SUB_l),
        names, img_paths, False,
        np.array(tr, dtype=np.int64), np.array(va, dtype=np.int64), np.array(te, dtype=np.int64),
        True,
    )


X_RAW, O, IMG, SUB, NAMES, IMG_PATHS, HAS_REAL_IMGS, TR_IDX, VA_IDX, TE_IDX, IS_SYNTHETIC = load_eeg_dataset()

if CFG.SPLIT_MODE == "image_disjoint":
    assert not (set(IMG[TR_IDX].tolist()) & set(IMG[TE_IDX].tolist())), "LEAKAGE: train & test share images!"
    assert not (set(IMG[VA_IDX].tolist()) & set(IMG[TE_IDX].tolist())), "LEAKAGE: val & test share images!"

N_TOTAL = len(IMG)
print(f"[✓] Trials: {N_TOTAL} | Split Train={len(TR_IDX)}, Val={len(VA_IDX)}, Test={len(TE_IDX)} | RealImages={HAS_REAL_IMGS}", flush=True)


# ==============================================================================
# 3. TRAIN-ONLY STANDARDIZATION & COMMON-MODE FLASH SUBTRACTION
# ==============================================================================
def preprocess_eeg_splits(X, tr_idx, norm_mode="train_set", flash_subtract=True):
    X_proc = X.float().clone()
    flash_template = None
    if flash_subtract:
        # Orthogonal common-mode visual-onset subtraction computed strictly on train trials
        flash_template = X_proc[tr_idx].mean(dim=0)  # (128, 440)
        denom = (flash_template.pow(2).sum() + 1e-8)
        beta = (X_proc * flash_template.unsqueeze(0)).sum(dim=(1, 2), keepdim=True) / denom
        X_proc = X_proc - beta * flash_template.unsqueeze(0)

    if norm_mode == "train_set":
        tr_sub = X_proc[tr_idx]
        ch_mean = tr_sub.mean(dim=(0, 2), keepdim=True)
        ch_std = tr_sub.std(dim=(0, 2), keepdim=True) + 1e-6
        X_proc = (X_proc - ch_mean) / ch_std
    else:
        ch_mean = X_proc.mean(dim=-1, keepdim=True)
        ch_std = X_proc.std(dim=-1, keepdim=True) + 1e-6
        X_proc = (X_proc - ch_mean) / ch_std
    return X_proc, ch_mean, ch_std, flash_template


X_NORM, CH_MEAN, CH_STD, FLASH_TEMPLATE = preprocess_eeg_splits(
    X_RAW, TR_IDX, norm_mode=CFG.NORM_MODE, flash_subtract=CFG.FLASH_SUBTRACT
)
del X_RAW
gc.collect()


# ==============================================================================
# 4. OPENCLIP ViT-H/14 (1024-D IP-ADAPTER NATIVE SPACE) TARGET EMBEDDINGS
# ==============================================================================
uniq_imgs = sorted(set(IMG.tolist()))
img2idx = {im: i for i, im in enumerate(uniq_imgs)}
M_ALL = len(uniq_imgs)

synsets = sorted({NAMES[im].split("_")[0] for im in uniq_imgs})
syn2cls = {s: i for i, s in enumerate(synsets)}
cls2syn = {i: s for s, i in syn2cls.items()}
N_CLASSES = len(synsets)
img_cls = np.array([syn2cls[NAMES[im].split("_")[0]] for im in uniq_imgs], dtype=np.int64)


def build_clipH_targets():
    if os.path.exists(CLIP_CACHE_PATH):
        try:
            c = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
            valid_mode = (not HAS_REAL_IMGS) or (c.get("mode") == "openclip_vit_h14_real")
            if valid_mode and c["emb"].shape[0] == M_ALL and c["emb"].shape[1] == CFG.CLIP_DIM:
                print(f"[✓] Loaded cached OpenCLIP ViT-H/14 embeddings ({c.get('mode')}): {tuple(c['emb'].shape)}", flush=True)
                return c["emb"], c["norms"], c["mode"]
        except Exception:
            pass

    if HAS_REAL_IMGS:
        try:
            from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor
            print("[+] Loading `h94/IP-Adapter` OpenCLIP ViT-H/14 image_encoder (1024-D)...", flush=True)
            vis_enc = CLIPVisionModelWithProjection.from_pretrained(
                "h94/IP-Adapter", subfolder="models/image_encoder", torch_dtype=torch.float16
            ).to(DEVICE).eval()
            # h94/IP-Adapter models/image_encoder omits preprocessor_config.json -> build OpenCLIP ViT-H/14 processor explicitly
            proc = CLIPImageProcessor(
                do_resize=True, size={"shortest_edge": 224},
                do_center_crop=True, crop_size={"height": 224, "width": 224},
                do_rescale=True, rescale_factor=1.0 / 255.0,
                do_normalize=True,
                image_mean=[0.48145466, 0.4578275, 0.40821073],
                image_std=[0.26862954, 0.26130258, 0.27577711],
            )
            chunks = []
            t_clip0 = time.time()
            n_batches = (M_ALL + 63) // 64
            with torch.no_grad():
                for b_i, k in enumerate(range(0, M_ALL, 64), 1):
                    pils = []
                    for im in uniq_imgs[k : k + 64]:
                        p = IMG_PATHS[im]
                        pils.append(Image.open(p).convert("RGB") if (p and os.path.exists(p)) else Image.new("RGB", (224, 224), (128, 128, 128)))
                    px = proc(images=pils, return_tensors="pt").pixel_values.to(DEVICE, dtype=torch.float16)
                    out = vis_enc(pixel_values=px).image_embeds.float().cpu()
                    chunks.append(out)
                    if b_i == 1 or b_i == n_batches or b_i % max(1, n_batches // 5) == 0:
                        el = time.time() - t_clip0
                        eta = (el / b_i) * (n_batches - b_i)
                        print(f"    [CLIP-H Encode] batch {b_i:02d}/{n_batches:02d} ({100.0*b_i/n_batches:5.1f}%) | elapsed={el:.1f}s | ETA={eta:.1f}s", flush=True)
            raw_emb = torch.cat(chunks, dim=0)
            norms = raw_emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            normed = raw_emb / norms
            torch.save({"emb": normed, "norms": norms, "mode": "openclip_vit_h14_real"}, CLIP_CACHE_PATH)
            del vis_enc, proc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return normed, norms, "openclip_vit_h14_real"
        except Exception as e:
            print(f"[!] Could not encode real CLIP-H embeddings ({e}); falling back to semantic prototypes.", flush=True)

    # Structured semantic class-prototype 1024-D space (used if offline / synthetic dry-run)
    rng = np.random.RandomState(CFG.SEED + 99)
    cls_centers = torch.from_numpy(rng.randn(N_CLASSES, CFG.CLIP_DIM).astype(np.float32))
    cls_centers = F.normalize(cls_centers, dim=-1)
    raw = cls_centers[torch.from_numpy(img_cls)] + 0.12 * torch.from_numpy(rng.randn(M_ALL, CFG.CLIP_DIM).astype(np.float32))
    normed = F.normalize(raw, dim=-1)
    norms = torch.full((M_ALL, 1), 20.0)
    torch.save({"emb": normed, "norms": norms, "mode": "semantic_1024_fallback"}, CLIP_CACHE_PATH)
    return normed, norms, "semantic_1024_fallback"


CLIP_TARGET_EMB, CLIP_TARGET_NORMS, CLIP_TARGET_MODE = build_clipH_targets()
CLIP_TARGET_EMB = CLIP_TARGET_EMB.to(DEVICE)
MEAN_CLIP_NORM = float(CLIP_TARGET_NORMS.mean().item())
print(f"[✓] CLIP-H Targets Ready ({CLIP_TARGET_MODE}) | mean_norm={MEAN_CLIP_NORM:.2f}", flush=True)


# ==============================================================================
# 5. UPGRADED ARCHITECTURE: MORLET-SCALP-CONFORMER-GRL + DYNAMIC POOLING
# ==============================================================================
GRID_INDICES = [
    [-1, -1, -1, 0, 96, 64, 97, 1, -1, -1, -1],
    [-1, 32, 66, 33, 67, -1, 68, 34, 69, 35, -1],
    [65, 2, 36, 3, 37, 4, 38, 5, 39, 6, 70],
    [98, 99, 100, 101, 102, -1, 103, 104, 105, 106, 107],
    [40, 41, 7, 42, 8, -1, 9, 43, 10, 44, 45],
    [71, 72, 73, 74, 75, -1, 76, 77, 78, 79, 80],
    [-1, 11, 46, 12, 47, 13, 48, 14, 49, 15, -1],
    [-1, 108, 109, 110, 111, -1, 112, 113, 114, 115, -1],
    [16, 50, 17, 51, 18, 52, 19, 53, 20, 54, 21],
    [81, 82, 83, 84, 85, -1, 86, 87, 88, 89, 90],
    [116, 22, 55, 23, 56, 24, 57, 25, 58, 26, 123],
    [117, 59, 118, 60, 119, 61, 120, 62, 121, 63, 122],
    [27, 91, -1, 28, 92, -1, 93, 30, -1, 94, 31],
    [-1, -1, -1, 124, 125, 29, 126, 127, -1, -1, -1],
    [-1, -1, -1, -1, -1, 95, -1, -1, -1, -1, -1],
]


class MorletWaveletFilterbank(nn.Module):
    """5-Band Differentiable Morlet CWT (Theta 5 Hz -> High-Gamma 95 Hz)."""
    def __init__(self, in_channels=128, kernel_len=63, fs=1000):
        super().__init__()
        self.kernel_len = kernel_len
        center_freqs = [5.0, 10.5, 21.5, 50.0, 95.0]
        self.n_bands = len(center_freqs)
        t = torch.linspace(-(kernel_len // 2), kernel_len // 2, kernel_len) / fs
        filters = []
        for f0 in center_freqs:
            sigma = 4.0 / (2 * math.pi * f0 + 1e-5)
            w = torch.exp(-0.5 * (t / sigma) ** 2) * torch.cos(2 * math.pi * f0 * t)
            filters.append(w / (w.norm() + 1e-6))
        self.filters = nn.Parameter(torch.stack(filters).unsqueeze(1), requires_grad=True)  # (5, 1, K)

    def forward(self, x):
        # x: (B, 128, T) -> returns band envelope energy per channel (B, 5, 128, T)
        B, C, T = x.shape
        out = F.conv1d(x.reshape(B * C, 1, T), self.filters, padding=self.kernel_len // 2)[..., :T]
        return out.reshape(B, C, self.n_bands, T).permute(0, 2, 1, 3)


class AnatomicalScalpBranch(nn.Module):
    """Projects 5-band spectral features onto 15x11 anatomical scalp grid & extracts spatial tokens."""
    def __init__(self, n_bands=5, out_ch=128):
        super().__init__()
        grid = torch.tensor(GRID_INDICES, dtype=torch.long)
        self.H, self.W = grid.shape
        self.register_buffer("grid", grid)
        self.conv2d = nn.Sequential(
            nn.Conv2d(n_bands, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Conv1d(64, out_ch, kernel_size=1)

    def forward(self, spec):
        # spec: (B, 5, 128, T) -> downsample T//8 to match Conformer token length (55)
        B, Fb, C, T = spec.shape
        zero = torch.zeros(B, Fb, 1, T, device=spec.device, dtype=spec.dtype)
        padded = torch.cat([spec, zero], dim=2)
        idx = torch.where(self.grid < 0, torch.full_like(self.grid, C), self.grid).view(-1)
        scalp = padded[:, :, idx, :].view(B, Fb, self.H, self.W, T)  # (B, 5, 15, 11, T)
        # Pool temporally to 55 tokens first for super-fast 2D conv!
        scalp_t = F.avg_pool3d(scalp.permute(0, 1, 4, 2, 3), kernel_size=(8, 1, 1), stride=(8, 1, 1))
        T_tok = scalp_t.shape[2]
        feat2d = self.conv2d(scalp_t.permute(0, 2, 1, 3, 4).reshape(B * T_tok, Fb, self.H, self.W))
        feat2d = feat2d.reshape(B, T_tok, 64).transpose(1, 2)  # (B, 64, 55)
        return self.proj(feat2d).transpose(1, 2)  # (B, 55, out_ch)


class SpatialAttentionMixer(nn.Module):
    def __init__(self, in_ch, out_ch=128):
        super().__init__()
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size=1, groups=in_ch)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(in_ch, max(16, in_ch // 4), 1),
            nn.GELU(),
            nn.Conv1d(max(16, in_ch // 4), in_ch, 1),
            nn.Sigmoid(),
        )
        self.pw = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, bias=False), nn.BatchNorm1d(out_ch), nn.GELU())

    def forward(self, x):
        d = self.dw(x)
        return self.pw(d * self.se(d) + x)


class MultiScaleTemporalConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        b = out_ch // 4
        self.b1 = nn.Sequential(nn.Conv1d(in_ch, b, 3, stride=2, padding=1, bias=False), nn.BatchNorm1d(b), nn.GELU())
        self.b2 = nn.Sequential(nn.Conv1d(in_ch, b, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(b), nn.GELU())
        self.b3 = nn.Sequential(nn.Conv1d(in_ch, b, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(b), nn.GELU())
        self.b4 = nn.Sequential(nn.MaxPool1d(3, stride=2, padding=1), nn.Conv1d(in_ch, b, 1, bias=False), nn.BatchNorm1d(b), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv1d(b * 4, out_ch, 1, bias=False), nn.BatchNorm1d(out_ch), nn.GELU())

    def forward(self, x):
        return self.fuse(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1))


class ConformerBlock(nn.Module):
    def __init__(self, d_model, n_heads=8, dropout=0.15):
        super().__init__()
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model), nn.Dropout(dropout),
        )
        self.attn_ln = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.conv_ln = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, d_model * 2, 1)
        self.dw = nn.Conv1d(d_model, d_model, 15, padding=7, groups=d_model)
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, 1)
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model), nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)
        self.final_ln = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + 0.5 * self.ffn1(x)
        h = self.attn_ln(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(attn_out)
        c = F.glu(self.pw1(self.conv_ln(x).transpose(1, 2)), dim=1)
        c = self.pw2(F.gelu(self.bn(self.dw(c))))
        x = x + self.drop(c.transpose(1, 2))
        x = x + 0.5 * self.ffn2(x)
        return self.final_ln(x)


class GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_out):
        return -ctx.alpha * grad_out, None


class MorletConformerGRL(nn.Module):
    """
    Upgraded Option-2 EEG Foundation Aligner:
      - 5-Band Morlet Filterbank + Raw Signal + Spatial SE Mixer + 15x11 Scalp Branch
      - Multi-Scale Temporal Convs (440 -> 220 -> 110 -> 55 tokens)
      - Macaron Conformer Encoder + GRL Subject Discriminator
      - Dynamic Confidence Trial Attention Pooling
      - Outputs normalized latent `z_eeg`, 40-way `logits`, and 1024-D `clip_h_pred`
    """
    def __init__(self, n_ch=128, n_classes=40, n_subjects=6, embed_dim=512, clip_dim=1024, depth=4, heads=8, dropout=0.15, subject_mode="invariant"):
        super().__init__()
        self.subject_mode = subject_mode
        self.morlet = MorletWaveletFilterbank(in_channels=n_ch, kernel_len=63)
        self.scalp_branch = AnatomicalScalpBranch(n_bands=5, out_ch=128)
        self.spatial_mix = SpatialAttentionMixer(in_ch=n_ch * 6, out_ch=192)
        self.temporal = nn.Sequential(
            MultiScaleTemporalConv(192, 192),
            MultiScaleTemporalConv(192, 320),
            MultiScaleTemporalConv(320, embed_dim),
        )
        self.scalp_fuse = nn.Linear(128 + embed_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, 56, embed_dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.subj_embed = nn.Embedding(max(1, n_subjects), embed_dim) if subject_mode == "conditioned" else None
        self.blocks = nn.ModuleList([ConformerBlock(embed_dim, heads, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

        # Dynamic Confidence Trial Attention Pooler
        self.trial_attn = nn.Sequential(nn.Linear(embed_dim, 128), nn.Tanh(), nn.Linear(128, 1))

        # Subject-Invariant GRL Head
        self.subj_grl = nn.Sequential(nn.Linear(embed_dim, 128), nn.GELU(), nn.Linear(128, max(1, n_subjects)))

        # Dual Semantic + IP-Adapter 1024-D CLIP-H Visual Heads
        self.cls_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(embed_dim, n_classes),
        )
        self.clip_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(),
            nn.Linear(embed_dim, clip_dim),
        )

    def encode_trial(self, x, subj=None):
        B = x.size(0)
        spec = self.morlet(x)  # (B, 5, 128, 440)
        scalp_tok = self.scalp_branch(spec)  # (B, 55, 128)

        combined_1d = torch.cat([x, spec.reshape(B, -1, x.size(-1))], dim=1)  # (B, 768, 440)
        h = self.temporal(self.spatial_mix(combined_1d)).transpose(1, 2)  # (B, 55, D)
        min_t = min(h.size(1), scalp_tok.size(1))
        h = self.scalp_fuse(torch.cat([h[:, :min_t], scalp_tok[:, :min_t]], dim=-1))

        tokens = torch.cat([self.cls_token.expand(B, -1, -1), h], dim=1) + self.pos_embed[:, : min_t + 1]
        if self.subj_embed is not None and subj is not None:
            tokens = tokens + self.subj_embed(subj).unsqueeze(1)
        for blk in self.blocks:
            tokens = blk(tokens)
        return self.norm(tokens[:, 0])

    def pool_trials(self, z_trials):
        # z_trials: (K, D) -> confidence-weighted mean (1, D)
        scores = self.trial_attn(z_trials)  # (K, 1)
        w = F.softmax(scores, dim=0)
        return (w * z_trials).sum(dim=0, keepdim=True)

    def forward_heads(self, z, grl_alpha=0.15):
        logits = self.cls_head(z)
        clip_h = F.normalize(self.clip_proj(z), dim=-1)
        subj_logits = self.subj_grl(GradientReversalFn.apply(z, grl_alpha)) if self.subject_mode == "invariant" else None
        return logits, clip_h, subj_logits


# ==============================================================================
# 6. LOSSES, EVALUATION & TRAINING LOOP
# ==============================================================================
def symmetric_infonce_loss(z_eeg, z_img, tau=0.07):
    sim = torch.mm(F.normalize(z_eeg, dim=-1), F.normalize(z_img, dim=-1).t()) / tau
    labels = torch.arange(z_eeg.size(0), device=z_eeg.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels))


def supcon_loss(feats, labels, tau=0.10):
    f = F.normalize(feats, dim=-1)
    sim = torch.mm(f, f.t()) / tau
    eye = torch.eye(f.size(0), device=f.device)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).float() * (1.0 - eye)
    sim_masked = sim - 1e9 * eye
    log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
    pos_per_row = pos_mask.sum(dim=1)
    valid = pos_per_row > 0
    if not valid.any():
        return torch.tensor(0.0, device=f.device)
    return -(pos_mask[valid] * log_prob[valid]).sum(dim=1).div(pos_per_row[valid]).mean()


def augment_eeg_batch(x):
    if random.random() < 0.5:
        shift = random.randint(-12, 12)
        if shift != 0:
            x = torch.roll(x, shifts=shift, dims=-1)
    if random.random() < 0.5:
        x = x + torch.randn_like(x) * 0.04
    if random.random() < 0.35:
        drop_mask = (torch.rand(x.size(0), x.size(1), 1, device=x.device) > 0.05).float()
        x = x * drop_mask
    return x


# Build index lookups cleanly per split
subj_vals = sorted(set(SUB.tolist()))
SUB_REMAP = np.array([subj_vals.index(int(s)) for s in SUB], dtype=np.int64)
TRIAL_IMG_IDX = np.array([img2idx[int(im)] for im in IMG], dtype=np.int64)

tr_rows_by_img = defaultdict(list)
for r in TR_IDX:
    tr_rows_by_img[int(TRIAL_IMG_IDX[r])].append(int(r))
tr_img_keys = sorted(tr_rows_by_img.keys())


@torch.no_grad()
def evaluate_split(model, row_indices, split_name="Val"):
    model.eval()
    rows = np.asarray(row_indices, dtype=np.int64)
    z_all, logits_all, clip_all, y_all, s_all, im_all = [], [], [], [], [], []
    bs = 64
    for start in range(0, len(rows), bs):
        sl = rows[start : start + bs]
        xb = X_NORM[sl].to(DEVICE)
        sb = torch.as_tensor(SUB_REMAP[sl], device=DEVICE)
        with amp_autocast():
            z = model.encode_trial(xb, sb)
            logits, clip_h, _ = model.forward_heads(z, grl_alpha=0.0)
        z_all.append(z.float().cpu())
        logits_all.append(logits.float().cpu())
        clip_all.append(clip_h.float().cpu())
        y_all.extend(img_cls[TRIAL_IMG_IDX[sl]].tolist())
        s_all.extend(SUB[sl].tolist())
        im_all.extend(TRIAL_IMG_IDX[sl].tolist())

    z_all = torch.cat(z_all, dim=0)
    logits_all = torch.cat(logits_all, dim=0)
    clip_all = torch.cat(clip_all, dim=0)
    y_np = np.asarray(y_all)

    pred_1 = logits_all.argmax(dim=-1).numpy()
    top5_idx = torch.topk(logits_all, k=min(5, N_CLASSES), dim=-1).indices.numpy()
    top5_hit = [y_np[i] in top5_idx[i] for i in range(len(y_np))]

    st_acc = accuracy_score(y_np, pred_1) * 100.0
    st_bacc = balanced_accuracy_score(y_np, pred_1) * 100.0
    st_f1 = f1_score(y_np, pred_1, average="macro", zero_division=0) * 100.0
    st_top5 = np.mean(top5_hit) * 100.0

    # Dynamic Attention Multi-Trial Pooled Eval
    by_img = defaultdict(list)
    for pos, im in enumerate(im_all):
        by_img[im].append(pos)

    p_preds, p_trues, p_top5, p_clips, p_imgs = [], [], [], [], []
    for im, positions in sorted(by_img.items()):
        z_sub = z_all[positions].to(DEVICE)
        z_pool = model.pool_trials(z_sub)
        lg, ch, _ = model.forward_heads(z_pool, grl_alpha=0.0)
        lg = lg.float().cpu()[0]
        p_preds.append(int(lg.argmax().item()))
        p_trues.append(int(img_cls[im]))
        t5 = torch.topk(lg, k=min(5, N_CLASSES)).indices.tolist()
        p_top5.append(int(img_cls[im]) in t5)
        p_clips.append(ch.float().cpu()[0])
        p_imgs.append(im)

    p_acc = accuracy_score(p_trues, p_preds) * 100.0
    p_top5_acc = np.mean(p_top5) * 100.0

    # Zero-shot CLIP Retrieval (R@1, R@5, and 2-way / 10-way identification within split gallery)
    gal_imgs = torch.tensor(p_imgs, dtype=torch.long)
    gal_emb = CLIP_TARGET_EMB[gal_imgs].float().cpu()
    sim_mat = torch.mm(torch.stack(p_clips), gal_emb.t())  # (M_split, M_split)
    ranks = torch.argsort(sim_mat, dim=-1, descending=True)
    gt_idx = torch.arange(len(p_imgs)).unsqueeze(1)
    r1 = (ranks[:, :1] == gt_idx).any(dim=-1).float().mean().item() * 100.0
    r5 = (ranks[:, : min(5, len(p_imgs))] == gt_idx).any(dim=-1).float().mean().item() * 100.0

    # 2-way and 10-way pairwise CLIP identification (standard Brain3D/BrainVis protocol)
    rng_ev = np.random.RandomState(CFG.SEED)
    M_s = len(p_imgs)
    way2_hits, way10_hits = [], []
    if M_s >= 10:
        for i in range(M_s):
            neg = rng_ev.choice([j for j in range(M_s) if j != i], size=9, replace=False)
            way2_hits.append(bool(sim_mat[i, i] > sim_mat[i, neg[0]]))
            cands10 = [i] + neg.tolist()
            best10 = cands10[int(torch.argmax(sim_mat[i, cands10]).item())]
            way10_hits.append(bool(best10 == i))

    per_subj = {}
    s_np = np.asarray(s_all)
    for sid in sorted(set(s_all)):
        mask = s_np == sid
        per_subj[f"subj_{sid}"] = round(float(np.mean(pred_1[mask] == y_np[mask]) * 100.0), 2)

    return {
        "split": split_name,
        "n_trials": len(rows),
        "n_images": len(p_imgs),
        "single_trial_top1": round(st_acc, 2),
        "single_trial_top5": round(st_top5, 2),
        "single_trial_bacc": round(st_bacc, 2),
        "single_trial_macro_f1": round(st_f1, 2),
        "pooled_top1": round(p_acc, 2),
        "pooled_top5": round(p_top5_acc, 2),
        "clip_r1": round(r1, 2),
        "clip_r5": round(r5, 2),
        "way2_clip_acc": round(float(np.mean(way2_hits) * 100.0), 2) if way2_hits else 50.0,
        "way10_clip_acc": round(float(np.mean(way10_hits) * 100.0), 2) if way10_hits else 10.0,
        "per_subject": per_subj,
    }


def train_eeg_foundation():
    if os.environ.get("EEG3D_SKIP_EXISTING", "0") == "1" and os.path.exists(CKPT_PATH):
        ck_prev = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        if ck_prev.get("config", {}).get("clip_target_mode") == "openclip_vit_h14_real":
            print(f"[✓] EEG3D_SKIP_EXISTING=1 -> Reusing validated checkpoint at {CKPT_PATH} (Epoch {ck_prev['epoch']})", flush=True)
            return

    model = MorletConformerGRL(
        n_ch=CFG.N_CH,
        n_classes=N_CLASSES,
        n_subjects=len(subj_vals),
        embed_dim=CFG.EMBED_DIM,
        clip_dim=CFG.CLIP_DIM,
        depth=CFG.CONFORMER_LAYERS,
        heads=CFG.N_HEADS,
        dropout=CFG.DROPOUT,
        subject_mode=CFG.SUBJECT_MODE,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[✓] MorletConformerGRL Parameters: {n_params:,} ({n_params / 1e6:.2f}M)", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=CFG.WEIGHT_DECAY)
    total_steps = CFG.EPOCHS * CFG.STEPS_PER_EPOCH
    warmup_steps = CFG.WARMUP_EPOCHS * CFG.STEPS_PER_EPOCH

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.03, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = make_grad_scaler()

    best_val_score = -1.0
    history = []

    print("\n[+] Training EEG Foundation Aligner (Single-Trial + Dynamic Trial Pooling)...", flush=True)
    t_train_start = time.time()
    step_log_every = max(1, CFG.STEPS_PER_EPOCH // 3)
    for epoch in range(1, CFG.EPOCHS + 1):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        for step_i in range(1, CFG.STEPS_PER_EPOCH + 1):
            # Sample unique training images -> sample 1..K trials per image
            picked_imgs = random.sample(tr_img_keys, min(CFG.BATCH_IMAGES, len(tr_img_keys)))
            # Single-trial batch + pooled batch together!
            st_rows, st_img_targets = [], []
            pooled_rows_list, pooled_img_targets = [], []
            for im in picked_imgs:
                cand = tr_rows_by_img[im]
                r_single = random.choice(cand)
                st_rows.append(r_single)
                st_img_targets.append(im)
                k_pool = random.randint(1, min(CFG.POOL_K_MAX, len(cand)))
                pooled_rows_list.append(random.sample(cand, k_pool))
                pooled_img_targets.append(im)

            xb_st = augment_eeg_batch(X_NORM[st_rows].to(DEVICE))
            sb_st = torch.as_tensor(SUB_REMAP[st_rows], device=DEVICE)
            y_st = torch.as_tensor(img_cls[st_img_targets], dtype=torch.long, device=DEVICE)
            v_st = CLIP_TARGET_EMB[torch.as_tensor(st_img_targets, dtype=torch.long, device=DEVICE)]

            # Batch encode all pool trials in 1 forward pass
            flat_rows = [r for grp in pooled_rows_list for r in grp]
            xb_fl = augment_eeg_batch(X_NORM[flat_rows].to(DEVICE))
            sb_fl = torch.as_tensor(SUB_REMAP[flat_rows], device=DEVICE)
            y_pool = torch.as_tensor(img_cls[pooled_img_targets], dtype=torch.long, device=DEVICE)
            v_pool = CLIP_TARGET_EMB[torch.as_tensor(pooled_img_targets, dtype=torch.long, device=DEVICE)]

            optimizer.zero_grad(set_to_none=True)
            with amp_autocast():
                z_st = model.encode_trial(xb_st, sb_st)
                lg_st, ch_st, subj_lg = model.forward_heads(z_st, grl_alpha=0.15)

                z_fl = model.encode_trial(xb_fl, sb_fl)
                z_pooled_list = []
                offset = 0
                for grp in pooled_rows_list:
                    z_pooled_list.append(model.pool_trials(z_fl[offset : offset + len(grp)]))
                    offset += len(grp)
                z_pl = torch.cat(z_pooled_list, dim=0)
                lg_pl, ch_pl, _ = model.forward_heads(z_pl, grl_alpha=0.05)

                ce_loss = 0.55 * F.cross_entropy(lg_st, y_st, label_smoothing=0.05) + 0.45 * F.cross_entropy(lg_pl, y_pool, label_smoothing=0.05)
                nce_loss = 0.5 * symmetric_infonce_loss(ch_st.float(), v_st.float(), CFG.INFONCE_TAU) + 0.5 * symmetric_infonce_loss(ch_pl.float(), v_pool.float(), CFG.INFONCE_TAU)
                cos_loss = 0.5 * (1.0 - F.cosine_similarity(ch_st.float(), v_st.float()).mean()) + 0.5 * (1.0 - F.cosine_similarity(ch_pl.float(), v_pool.float()).mean())
                sup_loss = supcon_loss(torch.cat([z_st.float(), z_pl.float()], dim=0), torch.cat([y_st, y_pool], dim=0), CFG.SUPCON_TAU)

                loss = ce_loss + 0.45 * nce_loss + 0.35 * cos_loss + 0.20 * sup_loss
                if subj_lg is not None:
                    loss = loss + 0.12 * F.cross_entropy(subj_lg, sb_st)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += float(loss.item())
            if step_i % step_log_every == 0 and step_i < CFG.STEPS_PER_EPOCH:
                print(f"    Ep {epoch:02d}/{CFG.EPOCHS:02d} | step {step_i:02d}/{CFG.STEPS_PER_EPOCH:02d} ({100.0*step_i/CFG.STEPS_PER_EPOCH:4.0f}%) | avg_loss={loss_sum/step_i:.4f}", flush=True)

        val_m = evaluate_split(model, VA_IDX, split_name="Val")
        dt = time.time() - t0
        elapsed_all = time.time() - t_train_start
        eta_all_min = ((elapsed_all / epoch) * (CFG.EPOCHS - epoch)) / 60.0
        # Strict validation-only model selection
        val_score = 0.5 * val_m["single_trial_top1"] + 0.3 * val_m["pooled_top1"] + 0.2 * val_m["clip_r5"]
        history.append({"epoch": epoch, "loss": loss_sum / CFG.STEPS_PER_EPOCH, **val_m})

        mark = ""
        if val_score >= best_val_score:
            best_val_score = val_score
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "n_ch": CFG.N_CH,
                        "n_classes": N_CLASSES,
                        "n_subjects": len(subj_vals),
                        "embed_dim": CFG.EMBED_DIM,
                        "clip_dim": CFG.CLIP_DIM,
                        "depth": CFG.CONFORMER_LAYERS,
                        "heads": CFG.N_HEADS,
                        "dropout": CFG.DROPOUT,
                        "subject_mode": CFG.SUBJECT_MODE,
                        "split_mode": CFG.SPLIT_MODE,
                        "norm_mode": CFG.NORM_MODE,
                        "flash_subtract": CFG.FLASH_SUBTRACT,
                        "mean_clip_norm": MEAN_CLIP_NORM,
                        "clip_target_mode": CLIP_TARGET_MODE,
                        "is_synthetic": IS_SYNTHETIC,
                    },
                    "cls2syn": cls2syn,
                    "human_names": HUMAN_NAMES,
                    "subj_vals": subj_vals,
                    "preprocess": {
                        "ch_mean": CH_MEAN,
                        "ch_std": CH_STD,
                        "flash_template": FLASH_TEMPLATE,
                    },
                    "test_pack": {
                        "eeg_norm": X_NORM[TE_IDX].cpu(),
                        "img_indices": TRIAL_IMG_IDX[TE_IDX],
                        "img_names": [NAMES[uniq_imgs[im]] for im in TRIAL_IMG_IDX[TE_IDX]],
                        "img_paths": [IMG_PATHS[uniq_imgs[im]] for im in TRIAL_IMG_IDX[TE_IDX]],
                        "classes": img_cls[TRIAL_IMG_IDX[TE_IDX]],
                        "subjects": SUB[TE_IDX],
                        "clip_targets": CLIP_TARGET_EMB[torch.as_tensor(TRIAL_IMG_IDX[TE_IDX], dtype=torch.long)].cpu(),
                    },
                    "val_metrics": val_m,
                },
                CKPT_PATH,
            )
            mark = "  <-- [BEST VAL SAVED]"

        print(
            f"  Ep {epoch:02d}/{CFG.EPOCHS:02d} ({dt:4.1f}s | ETA {eta_all_min:4.1f}m) | Loss={loss_sum/CFG.STEPS_PER_EPOCH:.4f} | "
            f"Val ST-Top1={val_m['single_trial_top1']:5.2f}% | Pool-Top1={val_m['pooled_top1']:5.2f}% | "
            f"CLIP R@5={val_m['clip_r5']:5.2f}%{mark}",
            flush=True,
        )

    # Final Unseen Test Evaluation using strictly Val-Selected Checkpoint
    best_ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model_state_dict"])
    test_m = evaluate_split(model, TE_IDX, split_name="Test (Unseen)")

    print("\n" + "=" * 80)
    print(" CELL 1 UNSEEN TEST RESULTS (VALIDATED CHECKPOINT EPOCH %d)" % best_ck["epoch"])
    print("=" * 80)
    print(f"  Single-Trial Top-1 / Top-5 : {test_m['single_trial_top1']:.2f}% / {test_m['single_trial_top5']:.2f}%")
    print(f"  Single-Trial BalAcc / F1   : {test_m['single_trial_bacc']:.2f}% / {test_m['single_trial_macro_f1']:.2f}%")
    print(f"  Dynamic Pooled Top-1 / T5  : {test_m['pooled_top1']:.2f}% / {test_m['pooled_top5']:.2f}%")
    print(f"  CLIP-H Retrieval R@1 / R@5 : {test_m['clip_r1']:.2f}% / {test_m['clip_r5']:.2f}%")
    print(f"  CLIP 2-Way / 10-Way ID Acc : {test_m['way2_clip_acc']:.2f}% / {test_m['way10_clip_acc']:.2f}%")
    print(f"  Per-Subject Breakdown      : {test_m['per_subject']}")
    print(f"  Saved Checkpoint           : {CKPT_PATH}")
    print("  Next Step                  : Run Cell 2 (02_OneStep_2D_to_3D_Eval/02_1step_2d_to_3d_eval.py)")
    print("=" * 80, flush=True)

    pd.DataFrame([test_m]).drop(columns=["per_subject"]).to_csv(
        os.path.join(CFG.WORK_ROOT, "eeg_classification_metrics.csv"), index=False
    )
    with open(os.path.join(CFG.WORK_ROOT, "eeg_classification_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"val": best_ck["val_metrics"], "test": test_m}, f, indent=2)


if __name__ == "__main__":
    train_eeg_foundation()
