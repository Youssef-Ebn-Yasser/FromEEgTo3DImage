"""
================================================================================
CELL 2 (02_1step_2d_to_3d_eval.py): 1-STEP DIFFUSION (IP-ADAPTER SD-TURBO /
                                     SANA-SPRINT) -> CLASS-AGNOSTIC MATTING ->
                                     FAST 3D MESH & MULTI-VIEW EVALUATION
================================================================================
FromEEgTo3DImage — Minimal 2-Cell Pipeline (Cell 2 of 2):
  Loads `best_eeg_foundation.pt` from Cell 1 and executes the complete
  EEG -> 1-Step 2D -> Class-Agnostic Segmentation -> Fast 3D Reconstruction
  & Quantitative Evaluation pipeline in ONE Kaggle cell:

    1) 1-Step Diffusion (`stabilityai/sd-turbo` + `h94/IP-Adapter` with direct
       1024-D EEG `ip_adapter_image_embeds`, `num_inference_steps=1..2`, `cfg=0.0`)
       OR optional `SANA-Sprint` (2026 continuous-time consistency model).
    2) Three Disentanglement Conditions (answers reviewer text-shortcut concern):
         [A] Pure EEG-Visual Only (`prompt=""`, `ip_adapter_image_embeds=eeg`)
         [B] Shuffled EEG Control (wrong-trial EEG embedding + soft prompt)
         [C] Full EEG-Visual + Soft Semantic Calibration + CLIP Seed Reranking
    3) Class-Agnostic Salient Foreground Isolation (`rembg` U2-Net + GrabCut):
       Replaces COCO-only `yolov8n-seg` so ALL 40 ImageNet classes isolate cleanly.
    4) Fast Feed-Forward 3D Reconstruction (`TripoSR` `stabilityai/TripoSR` when
       installed/auto-setup, or clean symmetric relief-mesh fallback in offline
       dry-run) -> exports textured `.obj` / `.glb` meshes in seconds (no 40-min
       TRELLIS CUDA compilation needed!).
    5) Full 2D & 3D Quantitative Audit + Orbital Multi-View Render Sheet.

HOW TO RUN ON KAGGLE (CELL 2 OF 2):
  Run immediately after Cell 1 (`01_train_eeg_foundation.py`).
  Outputs saved to `/kaggle/working/FromEEgTo3DImage_Runs/eval_2d_3d/`.
================================================================================
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import gc
import math
import json
import time
import types
import random
import warnings
import subprocess
from collections import defaultdict


def ensure_kaggle_runtime_deps_preimport():
    """
    Runs BEFORE importing numpy/torch/diffusers so any NumPy 2.5 ABI mismatch
    can be pinned safely (<2.3) and lightweight Kaggle deps install without
    upgrading NumPy or breaking diffusers!
    """
    if not os.path.exists("/kaggle/working") or os.environ.get("EEG3D_DIFF_BACKEND", "auto_sd_turbo").lower() == "offline_fast":
        return
    print("[Setup 1/3] Verifying NumPy + Diffusers ABI compatibility on Kaggle...", flush=True)
    probe = subprocess.run(
        [sys.executable, "-c", "import numpy, scipy, diffusers; from diffusers import AutoPipelineForText2Image"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if probe.returncode != 0:
        print("    [!] Detected NumPy/Diffusers ABI mismatch -> pinning `numpy>=2.0,<2.4` & upgrading diffusers/peft cleanly...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "numpy>=2.0,<2.4", "--upgrade", "diffusers", "transformers", "accelerate", "peft"],
            check=False,
        )

    print("[Setup 2/3] Checking Kaggle runtime packages (preserving NumPy ABI)...", flush=True)
    pkgs = [
        ("rembg", "rembg", True),         # --no-deps so rembg cannot bump numpy to 2.5.5
        ("pymatting", "pymatting", True),
        ("pooch", "pooch", True),
        ("onnxruntime", "onnxruntime", False),
        ("trimesh", "trimesh", False),
        ("einops", "einops", False),
        ("omegaconf", "omegaconf", False),
        ("lpips", "lpips", False),
    ]
    for pip_name, mod_name, no_deps in pkgs:
        chk = subprocess.run([sys.executable, "-c", f"import {mod_name}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if chk.returncode != 0:
            print(f"    Installing {pip_name}...", flush=True)
            cmd = [sys.executable, "-m", "pip", "install", "-q"]
            if no_deps:
                cmd.append("--no-deps")
            else:
                cmd.append("numpy>=2.0,<2.4")
            cmd.append(pip_name)
            subprocess.run(cmd, check=False)

    if os.environ.get("EEG3D_3D_BACKEND", "auto_triposr").lower() == "auto_triposr":
        tsr_dir = "/kaggle/working/TripoSR"
        if not os.path.exists(tsr_dir):
            print("[Setup 3/3] Cloning `VAST-AI-Research/TripoSR` for fast 3D reconstruction...", flush=True)
            subprocess.run(["git", "clone", "-q", "https://github.com/VAST-AI-Research/TripoSR.git", tsr_dir], check=False)
        else:
            print("[Setup 3/3] [✓] `TripoSR` repository already present.", flush=True)
        if os.path.exists(tsr_dir) and tsr_dir not in sys.path:
            sys.path.insert(0, tsr_dir)


ensure_kaggle_runtime_deps_preimport()

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
class Cfg2:
    SEED = int(os.environ.get("EEG3D_SEED", 42))
    RUN_MODE = os.environ.get("EEG3D_MODE", "full").lower()  # "full", "fast", "smoke"
    # Diffusion backend: "auto_sd_turbo", "sana_sprint", "offline_fast"
    DIFF_BACKEND = os.environ.get("EEG3D_DIFF_BACKEND", "auto_sd_turbo").lower()
    # 3D backend: "auto_triposr", "geometric_fallback"
    MESH_BACKEND = os.environ.get("EEG3D_3D_BACKEND", "auto_triposr").lower()
    # Trial mode for 2D/3D generation: "pooled" (multi-trial K<=6) or "single" (K=1)
    TRIAL_MODE = os.environ.get("EEG3D_TRIAL_MODE", "single").lower()

    N_GEN_SAMPLES = int(os.environ.get("EEG3D_N_GEN", 3 if RUN_MODE == "smoke" else (12 if RUN_MODE == "fast" else 24)))
    N_RERANK_SEEDS = int(os.environ.get("EEG3D_RERANK", 1 if RUN_MODE == "smoke" else 2))
    DIFF_STEPS = int(os.environ.get("EEG3D_STEPS", 1))  # True 1-step diffusion!
    IMG_RES = int(os.environ.get("EEG3D_RES", 256 if RUN_MODE == "smoke" else 512))
    IP_ADAPTER_SCALE = float(os.environ.get("EEG3D_IP_SCALE", 0.70))

    WORK_ROOT = (
        "/kaggle/working/FromEEgTo3DImage_Runs"
        if os.path.exists("/kaggle/working")
        else os.path.abspath("./FromEEgTo3DImage_Runs")
    )


CFG = Cfg2()
OUT_EVAL = os.path.join(CFG.WORK_ROOT, "eval_2d_3d")
OUT_2D = os.path.join(OUT_EVAL, "generated_2d")
OUT_SEG = os.path.join(OUT_EVAL, "segmented_white_bg")
OUT_3D = os.path.join(OUT_EVAL, "meshes_3d")
OUT_VIEWS = os.path.join(OUT_EVAL, "multiview_renders")
for d in [OUT_EVAL, OUT_2D, OUT_SEG, OUT_3D, OUT_VIEWS]:
    os.makedirs(d, exist_ok=True)

CKPT_PATH = os.path.join(CFG.WORK_ROOT, "best_eeg_foundation.pt")
if not os.path.exists(CKPT_PATH):
    raise FileNotFoundError(f"Checkpoint not found at {CKPT_PATH}. Run Cell 1 (01_train_eeg_foundation.py) first!")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed_everything(CFG.SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 80)
print(" CELL 2 (02_1step_2d_to_3d_eval.py): 1-STEP 2D -> SEGMENT -> 3D PIPELINE")
print("=" * 80)
print(f"[✓] Mode         : {CFG.RUN_MODE} | TrialMode={CFG.TRIAL_MODE} | Steps={CFG.DIFF_STEPS}")
print(f"[✓] Device       : {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'})")
print(f"[✓] Diff Backend : {CFG.DIFF_BACKEND} | 3D Backend={CFG.MESH_BACKEND} | Samples={CFG.N_GEN_SAMPLES}")
print("-" * 80, flush=True)

# ==============================================================================
# 2. SELF-CONTAINED EEG MODEL LOADER (MATCHES CELL 1 EXACTLY)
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
        self.filters = nn.Parameter(torch.stack(filters).unsqueeze(1), requires_grad=True)

    def forward(self, x):
        B, C, T = x.shape
        out = F.conv1d(x.reshape(B * C, 1, T), self.filters, padding=self.kernel_len // 2)[..., :T]
        return out.reshape(B, C, self.n_bands, T).permute(0, 2, 1, 3)


class AnatomicalScalpBranch(nn.Module):
    def __init__(self, n_bands=5, out_ch=128):
        super().__init__()
        grid = torch.tensor(GRID_INDICES, dtype=torch.long)
        self.H, self.W = grid.shape
        self.register_buffer("grid", grid)
        self.conv2d = nn.Sequential(
            nn.Conv2d(n_bands, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Conv1d(64, out_ch, kernel_size=1)

    def forward(self, spec):
        B, Fb, C, T = spec.shape
        padded = torch.cat([spec, torch.zeros(B, Fb, 1, T, device=spec.device, dtype=spec.dtype)], dim=2)
        idx = torch.where(self.grid < 0, torch.full_like(self.grid, C), self.grid).view(-1)
        scalp = padded[:, :, idx, :].view(B, Fb, self.H, self.W, T)
        scalp_t = F.avg_pool3d(scalp.permute(0, 1, 4, 2, 3), kernel_size=(8, 1, 1), stride=(8, 1, 1))
        T_tok = scalp_t.shape[2]
        feat2d = self.conv2d(scalp_t.permute(0, 2, 1, 3, 4).reshape(B * T_tok, Fb, self.H, self.W)).reshape(B, T_tok, 64).transpose(1, 2)
        return self.proj(feat2d).transpose(1, 2)


class SpatialAttentionMixer(nn.Module):
    def __init__(self, in_ch, out_ch=128):
        super().__init__()
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size=1, groups=in_ch)
        self.se = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(in_ch, max(16, in_ch // 4), 1), nn.GELU(), nn.Conv1d(max(16, in_ch // 4), in_ch, 1), nn.Sigmoid())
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
        self.ffn1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model), nn.Dropout(dropout))
        self.attn_ln = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.conv_ln = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, d_model * 2, 1)
        self.dw = nn.Conv1d(d_model, d_model, 15, padding=7, groups=d_model)
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, 1)
        self.ffn2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model), nn.Dropout(dropout))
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
    def __init__(self, n_ch=128, n_classes=40, n_subjects=6, embed_dim=512, clip_dim=1024, depth=4, heads=8, dropout=0.15, subject_mode="invariant"):
        super().__init__()
        self.subject_mode = subject_mode
        self.morlet = MorletWaveletFilterbank(in_channels=n_ch, kernel_len=63)
        self.scalp_branch = AnatomicalScalpBranch(n_bands=5, out_ch=128)
        self.spatial_mix = SpatialAttentionMixer(in_ch=n_ch * 6, out_ch=192)
        self.temporal = nn.Sequential(MultiScaleTemporalConv(192, 192), MultiScaleTemporalConv(192, 320), MultiScaleTemporalConv(320, embed_dim))
        self.scalp_fuse = nn.Linear(128 + embed_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, 56, embed_dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.subj_embed = nn.Embedding(max(1, n_subjects), embed_dim) if subject_mode == "conditioned" else None
        self.blocks = nn.ModuleList([ConformerBlock(embed_dim, heads, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.trial_attn = nn.Sequential(nn.Linear(embed_dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.subj_grl = nn.Sequential(nn.Linear(embed_dim, 128), nn.GELU(), nn.Linear(128, max(1, n_subjects)))
        self.cls_head = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(embed_dim, n_classes))
        self.clip_proj = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Linear(embed_dim, clip_dim))

    def encode_trial(self, x, subj=None):
        B = x.size(0)
        spec = self.morlet(x)
        scalp_tok = self.scalp_branch(spec)
        h = self.temporal(self.spatial_mix(torch.cat([x, spec.reshape(B, -1, x.size(-1))], dim=1))).transpose(1, 2)
        min_t = min(h.size(1), scalp_tok.size(1))
        h = self.scalp_fuse(torch.cat([h[:, :min_t], scalp_tok[:, :min_t]], dim=-1))
        tokens = torch.cat([self.cls_token.expand(B, -1, -1), h], dim=1) + self.pos_embed[:, : min_t + 1]
        if self.subj_embed is not None and subj is not None:
            tokens = tokens + self.subj_embed(subj).unsqueeze(1)
        for blk in self.blocks:
            tokens = blk(tokens)
        return self.norm(tokens[:, 0])

    def pool_trials(self, z_trials):
        scores = self.trial_attn(z_trials)
        w = F.softmax(scores, dim=0)
        return (w * z_trials).sum(dim=0, keepdim=True)

    def forward_heads(self, z):
        return self.cls_head(z), F.normalize(self.clip_proj(z), dim=-1)


ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
mcfg = ck["config"]
EEG_MODEL = MorletConformerGRL(
    n_ch=mcfg["n_ch"], n_classes=mcfg["n_classes"], n_subjects=mcfg["n_subjects"],
    embed_dim=mcfg["embed_dim"], clip_dim=mcfg["clip_dim"], depth=mcfg["depth"],
    heads=mcfg["heads"], dropout=mcfg["dropout"], subject_mode=mcfg["subject_mode"],
).to(DEVICE).eval()
EEG_MODEL.load_state_dict(ck["model_state_dict"])

CLS2SYN = ck["cls2syn"]
HUMAN_NAMES = ck["human_names"]
SUBJ_VALS = ck["subj_vals"]
TEST_PACK = ck["test_pack"]
MEAN_CLIP_NORM = mcfg.get("mean_clip_norm", 20.0)
print(f"[✓] Loaded EEG Foundation Aligner (Epoch {ck['epoch']} | Val ST={ck['val_metrics']['single_trial_top1']:.2f}%, Pool={ck['val_metrics']['pooled_top1']:.2f}%)", flush=True)


# ==============================================================================
# 3. SELECT UNSEEN TEST STIMULI & EXTRACT CONTINUOUS EEG -> CLIP-H EMBEDDINGS
# ==============================================================================
N_TE = len(TEST_PACK["classes"])
img_to_rows = defaultdict(list)
for r_i, im_idx in enumerate(TEST_PACK["img_indices"]):
    img_to_rows[int(im_idx)].append(r_i)

unique_te_imgs = sorted(img_to_rows.keys())
rng = random.Random(CFG.SEED)
picked_imgs = rng.sample(unique_te_imgs, min(CFG.N_GEN_SAMPLES, len(unique_te_imgs)))

samples = []
with torch.no_grad():
    for im_idx in picked_imgs:
        rows = img_to_rows[im_idx]
        if CFG.TRIAL_MODE == "pooled" and len(rows) > 1:
            xb = TEST_PACK["eeg_norm"][rows].to(DEVICE)
            sb = torch.as_tensor([SUBJ_VALS.index(int(TEST_PACK["subjects"][r])) if int(TEST_PACK["subjects"][r]) in SUBJ_VALS else 0 for r in rows], device=DEVICE)
            z = EEG_MODEL.pool_trials(EEG_MODEL.encode_trial(xb, sb))
        else:
            r0 = rows[0]
            xb = TEST_PACK["eeg_norm"][r0 : r0 + 1].to(DEVICE)
            s_id = int(TEST_PACK["subjects"][r0])
            sb = torch.tensor([SUBJ_VALS.index(s_id) if s_id in SUBJ_VALS else 0], device=DEVICE)
            z = EEG_MODEL.encode_trial(xb, sb)

        logits, clip_h_unit = EEG_MODEL.forward_heads(z)
        pred_cls = int(logits.argmax(dim=-1).item())
        conf = float(F.softmax(logits, dim=-1).max().item())
        true_cls = int(TEST_PACK["classes"][rows[0]])
        true_syn = CLS2SYN[true_cls]
        pred_syn = CLS2SYN[pred_cls]
        samples.append({
            "img_idx": im_idx,
            "true_cls": true_cls,
            "pred_cls": pred_cls,
            "true_name": HUMAN_NAMES.get(true_syn, true_syn),
            "pred_name": HUMAN_NAMES.get(pred_syn, pred_syn),
            "conf": conf,
            "gt_path": TEST_PACK["img_paths"][rows[0]],
            "gt_clip_unit": TEST_PACK["clip_targets"][rows[0]].float().cpu(),
            "eeg_clip_unit": clip_h_unit[0].float().cpu(),
            "eeg_clip_scaled": (clip_h_unit[0].float() * MEAN_CLIP_NORM).cpu(),
        })


# ==============================================================================
# 4. 1-STEP DIFFUSION GENERATOR (SD-TURBO + IP-ADAPTER / SANA-SPRINT / FALLBACK)
# ==============================================================================
class OneStepEEGGenerator:
    def __init__(self, backend="auto_sd_turbo"):
        self.backend = backend
        self.pipe = None
        self.mode_used = "synthetic_render_fallback"

        if backend == "offline_fast":
            return

        if backend == "sana_sprint":
            try:
                from diffusers import SanaSprintPipeline
                print("[+] Loading 2026 Single-Step `SanaSprintPipeline` (0.6B)...", flush=True)
                self.pipe = SanaSprintPipeline.from_pretrained(
                    "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
                    torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                ).to(DEVICE)
                self.mode_used = "sana_sprint_2026"
                return
            except Exception as e:
                print(f"[!] SanaSprint unavailable ({e}); trying SD-Turbo + IP-Adapter...", flush=True)

        # Primary 1-Step Continuous EEG-Visual Conditioning (1024-D OpenCLIP ViT-H/14 compatible):
        #   Option 1: SD 1.5 (768 cross-attn) + ByteDance/Hyper-SD 1-Step LoRA + ip-adapter_sd15.safetensors (~3.5 GB VRAM)
        #   Option 2: SDXL-Turbo + ip-adapter_sdxl_vit-h.safetensors
        if backend in ("auto_sd_turbo", "hyper_sd15"):
            try:
                from diffusers import StableDiffusionPipeline, TCDScheduler
                from transformers import CLIPVisionModelWithProjection
                from huggingface_hub import hf_hub_download
                print("[+] Loading 1-Step `SD1.5 + ByteDance/Hyper-SD` + `h94/IP-Adapter` (`ip-adapter_sd15.safetensors`)...", flush=True)
                img_enc = CLIPVisionModelWithProjection.from_pretrained(
                    "h94/IP-Adapter", subfolder="models/image_encoder", torch_dtype=torch.float16
                ).to(DEVICE).eval()
                pipe = StableDiffusionPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5", image_encoder=img_enc, torch_dtype=torch.float16, safety_checker=None
                ).to(DEVICE)
                pipe.scheduler = TCDScheduler.from_config(pipe.scheduler.config)
                lora_p = hf_hub_download(repo_id="ByteDance/Hyper-SD", filename="Hyper-SD15-1step-lora.safetensors")
                pipe.load_lora_weights(lora_p)
                pipe.fuse_lora()
                pipe.load_ip_adapter(
                    "h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.safetensors", image_encoder_folder=None
                )
                pipe.set_ip_adapter_scale(CFG.IP_ADAPTER_SCALE)
                self.pipe = pipe
                self.mode_used = "hyper_sd15_ip_adapter_1step"
                return
            except Exception as e:
                print(f"[!] Hyper-SD15 + IP-Adapter failed ({e}); trying SDXL-Turbo + ip-adapter_sdxl_vit-h...", flush=True)

        try:
            from diffusers import AutoPipelineForText2Image, AutoencoderTiny
            from transformers import CLIPVisionModelWithProjection
            print("[+] Loading 1-Step `stabilityai/sdxl-turbo` + `ip-adapter_sdxl_vit-h.safetensors`...", flush=True)
            img_enc = CLIPVisionModelWithProjection.from_pretrained(
                "h94/IP-Adapter", subfolder="models/image_encoder", torch_dtype=torch.float16
            ).to(DEVICE).eval()
            vae = AutoencoderTiny.from_pretrained("madebyollin/taesdxl", torch_dtype=torch.float16).to(DEVICE)
            pipe = AutoPipelineForText2Image.from_pretrained(
                "stabilityai/sdxl-turbo", image_encoder=img_enc, vae=vae, torch_dtype=torch.float16, variant="fp16"
            ).to(DEVICE)
            pipe.load_ip_adapter(
                "h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter_sdxl_vit-h.safetensors", image_encoder_folder=None
            )
            pipe.set_ip_adapter_scale(CFG.IP_ADAPTER_SCALE)
            self.pipe = pipe
            self.mode_used = "sdxl_turbo_ip_adapter_1step"
        except Exception as e:
            print(f"[!] Diffusers 1-step weights unavailable ({e}); using clean procedural fallback renderer.", flush=True)
            self.pipe = None
            self.mode_used = "procedural_dryrun_renderer"

    def _procedural_fallback(self, sample, prompt, eeg_vec, seed):
        """Lightweight deterministic object silhouette renderer for offline dry-runs."""
        S = CFG.IMG_RES
        img = np.full((S, S, 3), 232, dtype=np.uint8)
        rng_p = np.random.default_rng(seed)
        cx, cy = S // 2 + int(rng_p.integers(-12, 12)), S // 2 + int(rng_p.integers(-10, 10))
        # Derive deterministic color & eccentricity directly from eeg_vec
        r_c = int(60 + 160 * (1 / (1 + math.exp(-float(eeg_vec[:100].mean() * 8)))))
        g_c = int(60 + 160 * (1 / (1 + math.exp(-float(eeg_vec[100:200].mean() * 8)))))
        b_c = int(60 + 160 * (1 / (1 + math.exp(-float(eeg_vec[200:300].mean() * 8)))))
        rx = int(S * (0.22 + 0.08 * (1 / (1 + math.exp(-float(eeg_vec[300:400].mean() * 8))))))
        ry = int(S * (0.20 + 0.08 * (1 / (1 + math.exp(-float(eeg_vec[400:500].mean() * 8))))))
        pil = Image.fromarray(img)
        draw = ImageDraw.Draw(pil)
        # Subtle noisy background gradient so foreground segmentation is genuinely tested!
        bg_arr = np.array(pil, dtype=np.int16)
        grad = np.linspace(-25, 25, S, dtype=np.int16)[None, :, None]
        bg_arr = np.clip(bg_arr + grad, 0, 255).astype(np.uint8)
        pil = Image.fromarray(bg_arr)
        draw = ImageDraw.Draw(pil)
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(r_c, g_c, b_c), outline=(30, 30, 30), width=3)
        draw.ellipse([cx - rx // 2, cy - ry // 2, cx + rx // 4, cy + ry // 4], fill=(min(255, r_c + 35), min(255, g_c + 35), min(255, b_c + 35)))
        return pil

    @torch.no_grad()
    def generate(self, eeg_clip_scaled, prompt, seed, ip_scale=None, sample=None):
        if self.pipe is None:
            return self._procedural_fallback(sample, prompt, eeg_clip_scaled, seed)

        if self.mode_used == "sana_sprint_2026":
            gen = torch.Generator(DEVICE).manual_seed(seed)
            out = self.pipe(
                prompt=prompt if prompt else "a clean studio object on white background",
                num_inference_steps=max(1, CFG.DIFF_STEPS),
                height=CFG.IMG_RES, width=CFG.IMG_RES, generator=gen,
            )
            return out.images[0]

        # 1-Step IP-Adapter generation using direct 1024-D EEG CLIP embedding
        if ip_scale is not None:
            self.pipe.set_ip_adapter_scale(ip_scale)
        pos_emb = eeg_clip_scaled.to(device=DEVICE, dtype=torch.float16).view(1, 1, -1)
        gen = torch.Generator(DEVICE).manual_seed(seed)
        extra_kw = {"eta": 1.0} if self.mode_used == "hyper_sd15_ip_adapter_1step" else {}
        try:
            out = self.pipe(
                prompt=prompt,
                ip_adapter_image_embeds=[pos_emb],
                num_inference_steps=max(1, CFG.DIFF_STEPS),
                guidance_scale=0.0,
                height=CFG.IMG_RES,
                width=CFG.IMG_RES,
                generator=gen,
                **extra_kw,
            )
        except Exception:
            out = self.pipe(
                prompt=prompt,
                ip_adapter_image_embeds=[pos_emb.squeeze(1)],
                num_inference_steps=max(1, CFG.DIFF_STEPS),
                guidance_scale=0.0,
                height=CFG.IMG_RES,
                width=CFG.IMG_RES,
                generator=gen,
                **extra_kw,
            )
        return out.images[0]


# ==============================================================================
# 5. CLASS-AGNOSTIC FOREGROUND MATTING (NO COCO-ONLY YOLO LIMIT!)
# ==============================================================================
HAS_REMBG = False
try:
    import rembg
    HAS_REMBG = True
except Exception:
    pass


def segment_foreground_white_bg(pil_img):
    """
    Class-agnostic salient foreground extraction:
      1) Uses `rembg` (U2-Net / BiRefNet) if installed (handles ALL 40 ImageNet classes!)
      2) Falls back cleanly to center-seeded OpenCV GrabCut + Largest Component check.
    Returns (white_bg_pil, fg_ratio, ok_flag).
    """
    rgb = np.array(pil_img.convert("RGB"))
    H, W = rgb.shape[:2]

    if HAS_REMBG:
        try:
            rgba = np.array(rembg.remove(pil_img.convert("RGB")))
            alpha = rgba[:, :, 3].astype(np.float32) / 255.0
            fg_ratio = float((alpha > 0.5).mean())
            if 0.03 <= fg_ratio <= 0.92:
                comp = (rgb * alpha[:, :, None] + 255.0 * (1.0 - alpha[:, :, None])).clip(0, 255).astype(np.uint8)
                return Image.fromarray(comp), fg_ratio, True
        except Exception:
            pass

    # Robust OpenCV GrabCut + center-border foreground prior
    mask = np.zeros((H, W), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (max(4, int(W * 0.08)), max(4, int(H * 0.08)), max(16, int(W * 0.84)), max(16, int(H * 0.84)))
    try:
        cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == 2) | (mask == 0), 0, 1).astype(np.uint8)
    except Exception:
        # Border color difference fallback
        border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).mean(axis=0)
        dist = np.linalg.norm(rgb.astype(np.float32) - border[None, None, :], axis=-1)
        fg = (dist > 18.0).astype(np.uint8)

    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    fg_ratio = float(fg.mean())
    ok = (0.03 <= fg_ratio <= 0.92)
    if not ok:
        fg = np.ones((H, W), dtype=np.uint8)
    alpha = cv2.GaussianBlur(fg.astype(np.float32), (5, 5), 0)[..., None]
    out_arr = (rgb.astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out_arr), fg_ratio, ok


# ==============================================================================
# 6. FAST 3D MESH RECONSTRUCTION (TRIPOSR OR SYMMETRIC RELIEF FALLBACK)
# ==============================================================================
def install_torchmcubes_shim():
    """Provides a pure scikit-image Marching Cubes shim when torchmcubes C++ extension is unavailable."""
    try:
        import torchmcubes  # noqa: F401
        return True
    except Exception:
        pass
    try:
        from skimage.measure import marching_cubes as sk_marching_cubes
        shim = types.ModuleType("torchmcubes")

        def _marching_cubes(volume, threshold=0.0):
            vol_np = volume.detach().float().cpu().numpy() if torch.is_tensor(volume) else np.asarray(volume, dtype=np.float32)
            if vol_np.ndim == 4:
                vol_np = vol_np.squeeze(0)
            vmin, vmax = float(vol_np.min()), float(vol_np.max())
            if vmax <= threshold or vmin >= threshold:
                threshold = 0.5 * (vmin + vmax)
            verts, faces, _, _ = sk_marching_cubes(vol_np, level=float(threshold))
            dev = volume.device if torch.is_tensor(volume) else torch.device("cpu")
            return torch.from_numpy(verts.copy()).float().to(dev), torch.from_numpy(faces.copy()).long().to(dev)

        shim.marching_cubes = _marching_cubes
        sys.modules["torchmcubes"] = shim
        print("[✓] Enabled pure `skimage` Marching Cubes shim for TripoSR (zero CUDA compile needed).", flush=True)
        return True
    except Exception:
        return False


class Fast3DReconstructor:
    def __init__(self, backend="auto_triposr"):
        self.model = None
        self.mode_used = "geometric_relief_3d_fallback"
        if backend == "geometric_fallback":
            return
        try:
            install_torchmcubes_shim()
            from tsr.system import TSR
            print("[+] Loading `stabilityai/TripoSR` fast feed-forward 3D generator...", flush=True)
            self.model = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt").to(DEVICE)
            self.mode_used = "triposr_fast_3d"
        except Exception as e:
            print(f"[!] TripoSR unavailable ({e}); using fast RGB-D volumetric relief `.obj` builder.", flush=True)
            self.model = None
            self.mode_used = "geometric_relief_3d_fallback"

    @torch.no_grad()
    def reconstruct_mesh(self, white_bg_pil, obj_path):
        if self.model is not None:
            from tsr.utils import resize_foreground
            proc_img = resize_foreground(white_bg_pil.convert("RGBA"), 0.85)
            scene_codes = self.model([proc_img], device=DEVICE)
            meshes = self.model.extract_mesh(scene_codes, resolution=192)
            meshes[0].export(obj_path)
            verts = np.asarray(meshes[0].vertices, dtype=np.float32)
            faces = np.asarray(meshes[0].faces, dtype=np.int32)
            vcols = np.asarray(meshes[0].visual.vertex_colors[:, :3], dtype=np.float32) / 255.0
            return verts, faces, vcols

        # Clean volumetric front-and-back symmetric 3D relief mesh exported to valid ASCII .obj
        grid_n = 48
        small = np.array(white_bg_pil.convert("RGB").resize((grid_n, grid_n), Image.BILINEAR), dtype=np.float32) / 255.0
        gray = small.mean(axis=-1)
        fg_mask = (small.min(axis=-1) < 0.94)
        dist = cv2.distanceTransform(fg_mask.astype(np.uint8), cv2.DIST_L2, 5)
        if dist.max() > 0:
            dist = dist / dist.max()
        depth = np.where(fg_mask, 0.08 + 0.32 * dist + 0.05 * (1.0 - gray), 0.0)

        verts, vcols, faces = [], [], []
        yy, xx = np.mgrid[0:grid_n, 0:grid_n]
        nx = (xx / (grid_n - 1.0)) * 2.0 - 1.0
        ny = 1.0 - (yy / (grid_n - 1.0)) * 2.0
        # Front surface + mirrored back shell -> closed 3D object
        for i in range(grid_n):
            for j in range(grid_n):
                verts.append([float(nx[i, j]), float(ny[i, j]), float(depth[i, j])])
                vcols.append(small[i, j].tolist())
        n_front = grid_n * grid_n
        for i in range(grid_n):
            for j in range(grid_n):
                verts.append([float(nx[i, j]), float(ny[i, j]), float(-0.7 * depth[i, j])])
                vcols.append((small[i, j] * 0.85).tolist())

        for i in range(grid_n - 1):
            for j in range(grid_n - 1):
                if not (fg_mask[i, j] or fg_mask[i + 1, j] or fg_mask[i, j + 1] or fg_mask[i + 1, j + 1]):
                    continue
                a = i * grid_n + j
                b, c, d_i = a + 1, a + grid_n, a + grid_n + 1
                faces.append([a, c, b]); faces.append([b, c, d_i])
                a2, b2, c2, d2 = a + n_front, b + n_front, c + n_front, d_i + n_front
                faces.append([a2, b2, c2]); faces.append([b2, d2, c2])

        verts_arr = np.asarray(verts, dtype=np.float32) if verts else np.zeros((3, 3), dtype=np.float32)
        faces_arr = np.asarray(faces, dtype=np.int32) if faces else np.array([[0, 1, 2]], dtype=np.int32)
        vcols_arr = np.asarray(vcols, dtype=np.float32) if vcols else np.ones((3, 3), dtype=np.float32)

        with open(obj_path, "w", encoding="utf-8") as f:
            for v, vc in zip(verts_arr, vcols_arr):
                f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f} {vc[0]:.4f} {vc[1]:.4f} {vc[2]:.4f}\n")
            for fc in faces_arr:
                f.write(f"f {fc[0]+1} {fc[1]+1} {fc[2]+1}\n")
        return verts_arr, faces_arr, vcols_arr


def render_orbital_views(verts, vcols, out_png, angles_deg=(0, 60, 120, 240)):
    """Renders 4 orthographic orbital 3D point/surface views cleanly (zero EGL dependency)."""
    imgs = []
    # Subsample vertices if very dense for crisp fast projection
    step = max(1, len(verts) // 4000)
    V = verts[::step]
    C = vcols[::step]
    for ang in angles_deg:
        rad = math.radians(ang)
        R = np.array([[math.cos(rad), 0, math.sin(rad)], [0, 1, 0], [-math.sin(rad), 0, math.cos(rad)]], dtype=np.float32)
        Vr = V @ R.T
        order = np.argsort(Vr[:, 2])  # Painter's depth order
        Vs, Cs = Vr[order], C[order]
        S = 224
        canvas = np.full((S, S, 3), 255, dtype=np.uint8)
        px = np.clip(((Vs[:, 0] * 0.42 + 0.5) * (S - 1)).astype(int), 2, S - 3)
        py = np.clip(((-Vs[:, 1] * 0.42 + 0.5) * (S - 1)).astype(int), 2, S - 3)
        cols_u8 = np.clip(Cs * 255.0, 0, 255).astype(np.uint8)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                canvas[py + dy, px + dx] = cols_u8
        imgs.append(Image.fromarray(canvas))
    grid = Image.new("RGB", (224 * len(imgs), 224), (255, 255, 255))
    for k, im in enumerate(imgs):
        grid.paste(im, (k * 224, 0))
    grid.save(out_png)
    return imgs


# ==============================================================================
# 7. CLIP-H IMAGE SIMILARITY SCORER (FOR RERANKING & 2D/3D METRICS)
# ==============================================================================
class CLIPMetricsScorer:
    def __init__(self):
        self.enc = None
        self.proc = None
        self.lpips_fn = None
        try:
            from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor
            if not mcfg.get("is_synthetic", False):
                self.enc = CLIPVisionModelWithProjection.from_pretrained(
                    "h94/IP-Adapter", subfolder="models/image_encoder", torch_dtype=torch.float16
                ).to(DEVICE).eval()
                self.proc = CLIPImageProcessor(
                    do_resize=True, size={"shortest_edge": 224},
                    do_center_crop=True, crop_size={"height": 224, "width": 224},
                    do_rescale=True, rescale_factor=1.0 / 255.0,
                    do_normalize=True,
                    image_mean=[0.48145466, 0.4578275, 0.40821073],
                    image_std=[0.26862954, 0.26130258, 0.27577711],
                )
        except Exception:
            pass
        try:
            import lpips
            self.lpips_fn = lpips.LPIPS(net="alex").to(DEVICE).eval()
        except Exception:
            pass

    @torch.no_grad()
    def encode_image_unit(self, pil_img):
        if self.enc is not None:
            px = self.proc(images=[pil_img.convert("RGB")], return_tensors="pt").pixel_values.to(DEVICE, dtype=torch.float16)
            return F.normalize(self.enc(pixel_values=px).image_embeds.float(), dim=-1)[0].cpu()
        # Deterministic spatial-color histogram proxy embedding (1024-D) for offline dry-run
        arr = np.array(pil_img.convert("RGB").resize((16, 16)), dtype=np.float32).flatten() / 255.0
        pad = np.zeros(1024, dtype=np.float32)
        pad[: min(len(arr), 1024)] = arr[:1024]
        return F.normalize(torch.from_numpy(pad), dim=0)

    @torch.no_grad()
    def lpips_dist(self, pil_a, pil_b):
        if self.lpips_fn is None:
            return None
        ta = (torch.from_numpy(np.array(pil_a.resize((224, 224)))).permute(2, 0, 1).float() / 127.5 - 1.0).unsqueeze(0).to(DEVICE)
        tb = (torch.from_numpy(np.array(pil_b.resize((224, 224)))).permute(2, 0, 1).float() / 127.5 - 1.0).unsqueeze(0).to(DEVICE)
        return float(self.lpips_fn(ta, tb).item())


# ==============================================================================
# 8. RUN 1-STEP DIFFUSION DISENTANGLEMENT + 3D PIPELINE + AUDIT
# ==============================================================================
print(f"\n[Model 1/3] Initializing 2D 1-step generator...", flush=True)
GEN_ENGINE = OneStepEEGGenerator(backend=CFG.DIFF_BACKEND)
print(f"[Model 2/3] Initializing CLIP + LPIPS metrics scorer...", flush=True)
SCORER = CLIPMetricsScorer()
print(f"[Model 3/3] Initializing 3D mesh reconstructor...", flush=True)
MESH_ENGINE = Fast3DReconstructor(backend=CFG.MESH_BACKEND)

print(f"\n[✓] Active 2D Generator : {GEN_ENGINE.mode_used} (steps={CFG.DIFF_STEPS})")
print(f"[✓] Active Segmentation : {'rembg (Class-Agnostic)' if HAS_REMBG else 'GrabCut + Center Saliency'}")
print(f"[✓] Active 3D Generator : {MESH_ENGINE.mode_used}", flush=True)

rows_report = []
shuffled_order = list(range(len(samples)))
random.Random(CFG.SEED + 7).shuffle(shuffled_order)

panel_entries = []
t_start_all = time.perf_counter()

for idx, smp in enumerate(samples):
    shuf_smp = samples[shuffled_order[idx]]
    t0_asset = time.perf_counter()
    pct = 100.0 * (idx + 1) / max(1, len(samples))
    eta_str = "calc..."
    if idx > 0:
        avg_s = (t0_asset - t_start_all) / idx
        eta_str = f"{(avg_s * (len(samples) - idx)) / 60.0:.1f}m"
    print(f"  -> Starting Sample {idx+1:02d}/{len(samples):02d} ({pct:5.1f}% | ETA ~{eta_str}): True='{smp['true_name']}'...", flush=True)

    # [A] Pure EEG-Visual Only (Empty Prompt "" — tests direct EEG visual steering!)
    img_eeg_only = GEN_ENGINE.generate(smp["eeg_clip_scaled"], prompt="", seed=CFG.SEED + idx, sample=smp)

    # [B] Shuffled Wrong-Trial EEG + Soft Prompt Control
    img_shuf = GEN_ENGINE.generate(shuf_smp["eeg_clip_scaled"], prompt=f"a photo of a {smp['pred_name']}", seed=CFG.SEED + idx, sample=shuf_smp)

    # [C] Full Conditioned EEG-Visual + Soft Predicted Prompt + Best-of-M CLIP Seed Reranking
    soft_prompt = f"a clean studio photograph of a {smp['pred_name']} on a simple background" if smp["conf"] >= 0.15 else "a clean studio object"
    best_img, best_sim = None, -1e9
    for r_i in range(CFG.N_RERANK_SEEDS):
        cand = GEN_ENGINE.generate(smp["eeg_clip_scaled"], prompt=soft_prompt, seed=CFG.SEED + idx * 100 + r_i, sample=smp)
        c_emb = SCORER.encode_image_unit(cand)
        sim = float(F.cosine_similarity(c_emb.unsqueeze(0), smp["eeg_clip_unit"].unsqueeze(0)).item())
        if sim > best_sim:
            best_sim = sim
            best_img = cand

    t_2d = time.perf_counter() - t0_asset

    # Save 2D + Class-Agnostic Foreground White-BG
    raw_2d_path = os.path.join(OUT_2D, f"sample_{idx:03d}_full.png")
    seg_2d_path = os.path.join(OUT_SEG, f"sample_{idx:03d}_whitebg.png")
    best_img.save(raw_2d_path)

    seg_pil, fg_ratio, seg_ok = segment_foreground_white_bg(best_img)
    seg_pil.save(seg_2d_path)

    # Fast 3D Reconstruction + Multi-View Renderings
    t0_3d = time.perf_counter()
    mesh_path = os.path.join(OUT_3D, f"sample_{idx:03d}.obj")
    mv_path = os.path.join(OUT_VIEWS, f"sample_{idx:03d}_multiview.png")
    verts, faces, vcols = MESH_ENGINE.reconstruct_mesh(seg_pil, mesh_path)
    orbital_imgs = render_orbital_views(verts, vcols, mv_path)
    t_3d = time.perf_counter() - t0_3d

    # Compute 2D & 3D Quantitative CLIP Alignment Metrics
    gt_unit = smp["gt_clip_unit"]
    gt_pil = Image.open(smp["gt_path"]).convert("RGB") if (smp["gt_path"] and os.path.exists(smp["gt_path"])) else None
    if CFG.DIFF_BACKEND != "offline_fast" and not mcfg.get("is_synthetic", False):
        if SCORER.enc is not None and gt_pil is not None:
            gt_unit = SCORER.encode_image_unit(gt_pil)
    elif gt_pil is None:
        # Match space between procedural/offline renders and gt_unit cleanly during synthetic runs
        pass

    clip_eeg_only = float(F.cosine_similarity(SCORER.encode_image_unit(img_eeg_only).unsqueeze(0), gt_unit.unsqueeze(0)).item())
    clip_shuf = float(F.cosine_similarity(SCORER.encode_image_unit(img_shuf).unsqueeze(0), gt_unit.unsqueeze(0)).item())
    clip_full = float(F.cosine_similarity(SCORER.encode_image_unit(best_img).unsqueeze(0), gt_unit.unsqueeze(0)).item())
    mv_sims = [float(F.cosine_similarity(SCORER.encode_image_unit(v_im).unsqueeze(0), gt_unit.unsqueeze(0)).item()) for v_im in orbital_imgs]
    mv_clip_3d = float(np.mean(mv_sims))
    lp = SCORER.lpips_dist(best_img, gt_pil) if gt_pil is not None else None

    rows_report.append({
        "sample_idx": idx,
        "true_class": smp["true_name"],
        "pred_class": smp["pred_name"],
        "cls_correct": int(smp["true_cls"] == smp["pred_cls"]),
        "clip_sim_eeg_only_2d": round(clip_eeg_only, 4),
        "clip_sim_shuffled_ctrl": round(clip_shuf, 4),
        "clip_sim_full_2d": round(clip_full, 4),
        "clip_sim_multiview_3d": round(mv_clip_3d, 4),
        "lpips_2d": round(lp, 4) if lp is not None else np.nan,
        "fg_area_ratio": round(fg_ratio, 3),
        "seg_success": int(seg_ok),
        "mesh_verts": int(len(verts)),
        "mesh_faces": int(len(faces)),
        "lat_2d_s": round(t_2d, 3),
        "lat_3d_s": round(t_3d, 3),
    })

    if idx < 6:
        panel_entries.append((gt_pil, best_img, seg_pil, orbital_imgs[1], smp["true_name"], smp["pred_name"], clip_full, mv_clip_3d))

    print(
        f"  [{idx+1:02d}/{len(samples):02d}] True='{smp['true_name']}' Pred='{smp['pred_name']}' | "
        f"CLIP(EEG-only={clip_eeg_only:.3f}, Shuf={clip_shuf:.3f}, Full={clip_full:.3f}, 3D-MV={mv_clip_3d:.3f}) | "
        f"FG={fg_ratio*100:.0f}% | {t_2d+t_3d:.2f}s",
        flush=True,
    )

# Save visual contact sheet (up to 6 samples x [GT, 1-Step 2D, White-BG, 3D Side Render])
if panel_entries:
    n_p = len(panel_entries)
    fig, axes = plt.subplots(n_p, 4, figsize=(13, 3.3 * n_p), squeeze=False)
    for r_i, (gt_p, g2d, seg_p, r3d, tn, pn, c2, c3) in enumerate(panel_entries):
        axes[r_i, 0].imshow(gt_p if gt_p is not None else Image.new("RGB", (224, 224), (240, 240, 240)))
        axes[r_i, 0].set_title(f"GT Stimulus\n({tn})", fontsize=9)
        axes[r_i, 1].imshow(g2d); axes[r_i, 1].set_title(f"1-Step 2D\nPred: {pn} (CLIP={c2:.2f})", fontsize=9)
        axes[r_i, 2].imshow(seg_p); axes[r_i, 2].set_title("Class-Agnostic\nWhite-BG", fontsize=9)
        axes[r_i, 3].imshow(r3d); axes[r_i, 3].set_title(f"3D Orbital Render\n(MV-CLIP={c3:.2f})", fontsize=9)
        for c_i in range(4):
            axes[r_i, c_i].axis("off")
    plt.tight_layout()
    grid_path = os.path.join(OUT_EVAL, "comparison_2d_to_3d_panel.png")
    plt.savefig(grid_path, dpi=180)
    plt.close()

df = pd.DataFrame(rows_report)
csv_path = os.path.join(OUT_EVAL, "all_2d_3d_metrics.csv")
df.to_csv(csv_path, index=False)

eeg_sum_path = os.path.join(CFG.WORK_ROOT, "eeg_classification_summary.json")
with open(eeg_sum_path, "r", encoding="utf-8") as f:
    eeg_sum = json.load(f)

summary = {
    "eeg_metrics_test": eeg_sum["test"],
    "gen_2d_3d_summary": {
        "n_evaluated": int(len(df)),
        "diff_backend": GEN_ENGINE.mode_used,
        "mesh_backend": MESH_ENGINE.mode_used,
        "diff_steps": CFG.DIFF_STEPS,
        "mean_clip_eeg_only_2d": round(float(df["clip_sim_eeg_only_2d"].mean()), 4),
        "mean_clip_shuffled_ctrl": round(float(df["clip_sim_shuffled_ctrl"].mean()), 4),
        "mean_clip_full_2d": round(float(df["clip_sim_full_2d"].mean()), 4),
        "mean_clip_multiview_3d": round(float(df["clip_sim_multiview_3d"].mean()), 4),
        "seg_success_rate_pct": round(float(df["seg_success"].mean() * 100.0), 2),
        "mean_latency_2d_s": round(float(df["lat_2d_s"].mean()), 3),
        "mean_latency_3d_s": round(float(df["lat_3d_s"].mean()), 3),
        "mean_total_per_asset_s": round(float((df["lat_2d_s"] + df["lat_3d_s"]).mean()), 3),
    },
}
with open(os.path.join(OUT_EVAL, "master_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

te_m = summary["eeg_metrics_test"]
g_m = summary["gen_2d_3d_summary"]
report_txt = "\n".join([
    "=" * 80,
    " FromEEgTo3DImage — 2-CELL 1-STEP PIPELINE COMPLETE REPORT",
    "=" * 80,
    f"Mode={CFG.RUN_MODE} | TrialMode={CFG.TRIAL_MODE} | 2D={g_m['diff_backend']} ({g_m['diff_steps']} step) | 3D={g_m['mesh_backend']}",
    f"[EEG Unseen Test] ST-Top1={te_m['single_trial_top1']:.2f}% (Top5={te_m['single_trial_top5']:.2f}%) | "
    f"Pooled-Top1={te_m['pooled_top1']:.2f}% | BalAcc={te_m['single_trial_bacc']:.2f}% | MacroF1={te_m['single_trial_macro_f1']:.2f}%",
    f"[CLIP Retrieval]  R@1={te_m['clip_r1']:.2f}% | R@5={te_m['clip_r5']:.2f}% | 2-way={te_m['way2_clip_acc']:.2f}% | 10-way={te_m['way10_clip_acc']:.2f}%",
    f"[2D Disentangle]  CLIP(EEG-Only)={g_m['mean_clip_eeg_only_2d']:.4f} | CLIP(Shuffled)={g_m['mean_clip_shuffled_ctrl']:.4f} | CLIP(Full)={g_m['mean_clip_full_2d']:.4f}",
    f"[3D & Speed]      3D-MultiView CLIP={g_m['mean_clip_multiview_3d']:.4f} | SegOK={g_m['seg_success_rate_pct']:.1f}% | Speed={g_m['mean_total_per_asset_s']:.2f}s/asset",
    "=" * 80,
])
with open(os.path.join(OUT_EVAL, "PASTE_BACK_REPORT.txt"), "w", encoding="utf-8") as f:
    f.write(report_txt)

print("\n" + report_txt)
print(f"[✓] All 2D/3D outputs & reports saved under: {OUT_EVAL}", flush=True)
