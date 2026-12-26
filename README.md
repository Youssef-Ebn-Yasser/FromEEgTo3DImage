# FromEEgTo3DImage — 2-Cell Single-Step EEG-to-3D Pipeline

Ultra-short, zero-leakage **2-cell Kaggle pipeline** reconstructing 2D visual percepts and 3D meshes from scalp EEG signals using **1-step diffusion (`SD-Turbo + IP-Adapter` / `SANA-Sprint`)**, **class-agnostic foreground matting**, and **fast feed-forward 3D synthesis (`TripoSR`)**.

---

## 1. Why This Is Much Shorter & Stronger Than the Old 4-Cell Pipeline

| Component | Previous 4-Cell Pipeline | New `FromEEgTo3DImage` (2 Cells) |
|---|---|---|
| **Pipeline Length** | 4 cells (`~8+ hrs` ControlNet train + `~40 min` TRELLIS CUDA compile) | **2 self-contained `.py` cells (`~15 min` total)** |
| **EEG Backbone** | Raw `k=7` Conv + per-trial z-score + subject conditioning | **5-Band Morlet Filterbank + `15×11` Scalp Grid + Macaron Conformer + GRL** + train-set standardization + flash subtraction |
| **Diffusion Step** | 50-step SD 2.1 ControlNet driven mostly by discrete text prompts | **1-Step (`1-NFE`) Continuous `OpenCLIP ViT-H/14` `ip_adapter_image_embeds`** via `stabilityai/sd-turbo` (`guidance_scale=0.0`) or `SANA-Sprint` |
| **Segmentation** | COCO-only `yolov8n-seg` (fails on ~65% of ImageNet classes) | **Class-agnostic `rembg` (U2-Net) + GrabCut** with foreground sanity gate |
| **3D Synthesis** | Heavy TRELLIS source compile (frequent CUDA OOM on 16 GB T4) | **Fast feed-forward `TripoSR` (~1–2s/mesh)** + multi-view orbital CLIP evaluation |

### 2026 Single-Step Diffusion Context
Recent 2026 generative literature eliminated slow 50-step reverse diffusion chains via single-step / consistency models such as **SANA-Sprint** (continuous-time consistency + latent adversarial distillation), **MeanFlow**, **NitroFusion2**, **FlashControl**, and **SD-Turbo / SDXL-Turbo (ADD)**.  
By aligning EEG directly in Cell 1 to **`h94/IP-Adapter`'s native `1024-D` OpenCLIP ViT-H/14 projection space**, EEG embeddings steer **1-step `SD-Turbo` (`num_inference_steps=1`)** directly via continuous visual cross-attention — eliminating 8 hours of ControlNet training and removing the text-only prompt shortcut.

---

## 2. Folder Layout

```text
FromEEgTo3DImage/
├── LICENSE
├── README.md
├── .gitignore
├── 01_Train_EEG_Aligner/
│   └── 01_train_eeg_foundation.py       # CELL 1: Morlet-Conformer-GRL + Direct 1024-D CLIP-H Alignment
└── 02_OneStep_2D_to_3D_Eval/
    └── 02_1step_2d_to_3d_eval.py        # CELL 2: 1-Step Diffusion -> White-BG -> 3D Mesh + Full Metrics
```

---

## 3. How to Run on Kaggle (2 Cells Only)

Attach `evolutionaw/eegcvpr40` (and optionally ImageNet JPEGs) with **GPU T4 / P100** enabled:

### Kaggle Cell 1 (Train EEG Foundation Aligner)
```python
!git clone -q https://github.com/Youssef-Ebn-Yasser/FromEEgTo3DImage.git
%run FromEEgTo3DImage/01_Train_EEG_Aligner/01_train_eeg_foundation.py
```

### Kaggle Cell 2 (1-Step 2D -> Foreground Isolation -> 3D + Evaluation)
```python
# Automatically installs diffusers/rembg/trimesh and clones TripoSR on Kaggle if missing
%run FromEEgTo3DImage/02_OneStep_2D_to_3D_Eval/02_1step_2d_to_3d_eval.py
```

### Optional Environment Toggles
```python
import os
os.environ["EEG3D_SPLIT"] = "image_disjoint"     # "image_disjoint", "session_disjoint", or "loso"
os.environ["EEG3D_DIFF_BACKEND"] = "auto_sd_turbo"  # "auto_sd_turbo" (1-step IP-Adapter) or "sana_sprint"
os.environ["EEG3D_TRIAL_MODE"] = "single"        # "single" (K=1) or "pooled" (K<=6)
os.environ["EEG3D_STEPS"] = "1"                  # True single-step (1-NFE)
```

---

## 4. Outputs Saved to `/kaggle/working/FromEEgTo3DImage_Runs/`
- `best_eeg_foundation.pt` & `eeg_classification_metrics.csv`
- `eval_2d_3d/all_2d_3d_metrics.csv` (compares **EEG-Only (`prompt=""`)**, **Shuffled-EEG Control**, **Full Conditioned 2D**, and **Multi-View 3D CLIP similarity**)
- `eval_2d_3d/comparison_2d_to_3d_panel.png` & `eval_2d_3d/meshes_3d/*.obj`
- `eval_2d_3d/PASTE_BACK_REPORT.txt`
