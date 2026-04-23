# H-QSVT-X

**H-QSVT-X: Explainable Quantum-Self-Supervised Vision Transformer for Lung and Colon Cancer Classification**

> Vishal · Vinay Kukreja · Shiva Mehta  
> Centre for Research Impact & Outcome, Chitkara University, Punjab, India

---

## Overview

H-QSVT-X is a hybrid quantum-classical deep learning framework for five-class histopathological classification of lung and colon cancer on the [LC25000 dataset](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images).  
It integrates:

| Component | Role | Section |
|-----------|------|---------|
| **QGAN** (quantum-inspired GAN) | Class imbalance assessment & optional synthetic generation | §3.2.3 |
| **MAE** (Masked Autoencoder) | Self-supervised ViT pre-training | §3.3.1 |
| **SimCLR** | Contrastive self-supervised pre-training | §3.3.1 |
| **Quantum-Inspired Self-Attention** | Efficient long-range dependency modelling (classical GPU simulation) | §3.4.2 |
| **Depth-Aware Canny + LBP** | Edge and texture feature extraction | §3.5 |
| **Grad-CAM** | Clinical explainability heatmaps | §3.6 |

> **Note on quantum components:** All quantum modules are *quantum-inspired algorithms simulated on classical GPU hardware* using PennyLane and Qiskit. No physical quantum processor is required.

---

## Key Results

| Metric | Value |
|--------|-------|
| **Accuracy** | **98.40 %** |
| Precision (weighted) | 98.10 % |
| Recall (weighted) | 97.80 % |
| F1-Score (weighted) | 98.00 % |
| AUC-ROC | 0.997 |
| Quantum attention speedup vs. standard ViT | **33 %** |
| Precision gain from quantum attention | +4.2 % |
| Grad-CAM salient region coverage | 97.6 % |
| Classification confidence increase (Grad-CAM) | +15.3 % |
| MAE reconstruction loss | 0.024 |
| SimCLR contrastive loss | 0.012 |

---

## Repository Structure

```
H-QSVT-X/
├── README.md
├── requirements.txt
├── config.yaml                    # All hyperparameters
│
├── data/
│   └── prepare_dataset.py         # Stratified sampling + train/val/test split
│
├── preprocessing/
│   ├── normalization.py           # Min-Max normalisation (Eq. 1)
│   ├── augmentation.py            # Flip, rotation, zoom (Eq. 2)
│   └── qgan.py                    # Quantum-inspired GAN (Eqs. 3-5)
│
├── models/
│   ├── vit_backbone.py            # Patch embedding + ViT encoder
│   ├── ssl_pretraining.py         # MAE (Eqs. 6-7) + SimCLR (Eq. 8)
│   ├── quantum_attention.py       # Quantum-inspired self-attention (Eqs. 9-15)
│   ├── edge_texture.py            # Canny (Eqs. 16-17) + LBP (Eq. 18)
│   ├── classifier.py              # Fused feature classifier head
│   └── hqsvtx.py                  # Full H-QSVT-X pipeline assembly
│
├── training/
│   ├── train_ssl.py               # SSL pre-training loop (Phase 1)
│   ├── train_classifier.py        # Fine-tuning loop (Phase 2)
│   └── train_qgan.py              # QGAN training loop
│
├── evaluation/
│   ├── evaluate.py                # Full test-set evaluation + confusion matrix
│   ├── ablation_study.py          # Incremental ablation (V1-V6)
│   └── gradcam.py                 # Grad-CAM (Eqs. 19-22) + coverage/gain
│
├── utils/
│   ├── metrics.py                 # Accuracy, F1, AUC, specificity, IR
│   ├── visualization.py           # Training curves, QGAN curves, class dist.
│   └── logger.py                  # Unified JSON + console logger
│
└── results/                       # Auto-generated outputs
```

---

## Dataset

Download **LC25000** from Kaggle:

```bash
kaggle datasets download -d andrewmvd/lung-and-colon-cancer-histopathological-images
unzip lung-and-colon-cancer-histopathological-images.zip -d ./data/lc25000
```

Expected directory structure after unzip:

```
data/lc25000/
    colon_aca/   (5,000 images)
    colon_n/     (5,000 images)
    lung_aca/    (5,000 images)
    lung_n/      (5,000 images)
    lung_scc/    (5,000 images)
```

---

## Installation

```bash
git clone https://github.com/<your-username>/H-QSVT-X.git
cd H-QSVT-X

# Create virtual environment (Python 3.9+)
python -m venv venv
source venv/bin/activate          # Linux/macOS
# venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

---

## Quick Start — Reproducing All Results

### Step 1 — Prepare dataset

```bash
python data/prepare_dataset.py \
    --raw_root ./data/lc25000 \
    --out_root ./data/processed
```

Produces a stratified 700/150/150 per-class split (seed=42) and saves `data/processed/manifests/` CSV files.

### Step 2 — Train QGAN (imbalance assessment)

```bash
python training/train_qgan.py \
    --data_dir ./data/processed/train \
    --epochs 100 \
    --save_dir ./results/qgan
```

### Step 3 — SSL pre-training (MAE + SimCLR, Phase 1)

```bash
python training/train_ssl.py \
    --data_dir ./data/processed/train \
    --epochs 50 \
    --save_dir ./results/ssl
```

### Step 4 — Fine-tune classifier (Phase 2)

```bash
python training/train_classifier.py \
    --data_dir  ./data/processed \
    --ssl_weights ./results/ssl/best_ssl_encoder.pth \
    --epochs 30 \
    --save_dir ./results/classifier
```

### Step 5 — Evaluate

```bash
python evaluation/evaluate.py \
    --data_dir   ./data/processed/test \
    --checkpoint ./results/classifier/best_model.pth \
    --save_dir   ./results/evaluation
```

### Step 6 — Ablation study

```bash
python evaluation/ablation_study.py \
    --data_dir ./data/processed \
    --save_dir ./results/ablation
```

### Step 7 — Grad-CAM visualisation

```bash
python evaluation/gradcam.py \
    --data_dir   ./data/processed/test \
    --checkpoint ./results/classifier/best_model.pth \
    --save_dir   ./results/gradcam
```

---

## Implementation Details

| Setting | Value |
|---------|-------|
| GPU | L40S- 46GB |
| CPU | 16GB |
| Platform | Lightning AI studio |
| Python | 3.9.18 |
| PyTorch | 2.0.1 + CUDA 11.8 |
| Image size | 224 × 224 × 3 |
| Patch size | 16 × 16 (196 patches) |
| ViT embedding dim | 768 |
| Attention heads | 8 |
| SSL pre-training epochs | 50 (MAE) + 50 (SimCLR) |
| Fine-tuning epochs | 30 |
| Batch size | 32 |
| Base LR (Phase 1) | 2 × 10⁻⁵ (cosine annealing) |
| Base LR (Phase 2) | 5 × 10⁻⁶ (cosine annealing) |
| Optimizer | AdamW (β₁=0.9, β₂=0.999, ε=1e-8) |
| Weight decay | 1 × 10⁻⁴ |
| QGAN epochs | 100 (3.2 h/epoch) |
| QGAN optimizer | WGAN-GP, LR=2×10⁻⁴ |
| Random seed | 42 |

---

## Complexity Analysis

| Mode | Complexity | Notes |
|------|-----------|-------|
| Standard ViT self-attention | O(N²) | N = 196 patches |
| Quantum-inspired attention (this work, classical GPU) | O(N²/C), C≈1.5 | 33% wall-clock speedup |
| Theoretical quantum hardware | O(N log N) | Future fault-tolerant QPU |

> The 33% speedup is an empirical wall-clock measurement on the hardware listed above. The O(N log N) complexity is a theoretical projection for ideal fault-tolerant quantum processors (estimated availability: 5–10 years for medical imaging applications).

---

## Ablation Study (Table in §4.3)

| Variant | Components | Acc (%) |
|---------|------------|--------|
| V1 — Baseline | ViT (scratch) | ~82.1 |
| V2 — +MAE | + MAE pre-training | ~91.3 |
| V3 — +SimCLR | + SimCLR pre-training | ~93.8 |
| V4 — +QAttn | + Quantum-inspired attention | ~95.9 |
| V5 — +Edge/Texture | + Canny + LBP features | ~97.1 |
| **V6 — H-QSVT-X** | **Full model** | **98.4** |

Run `evaluation/ablation_study.py` to reproduce.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{vishal2025hqsvtx,
  title   = {H-QSVT-X: Explainable Quantum-Self-Supervised Vision Transformer for Lung and Colon Cancer Classification},
  author  = {Vishal, Vinay Kukreja and Mehta, Shiva},
  journal = {Under Review},
  year    = {2025}
}
```
Some training files cannot be uploaded to GitHub (file size should not exceed 25 MB).
---

## Data Availability

The LC25000 dataset is publicly available on Kaggle:  
[https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images)

Original source: Borkowski AA, Bui MM, Thomas LB, et al. *LC25000 Lung and colon histopathological image dataset.* [https://github.com/tampapath/lung_colon_image_set](https://github.com/tampapath/lung_colon_image_set)

---

## Acknowledgements

This work was conducted at the Centre for Research Impact & Outcome, Chitkara University Institute of Engineering and Technology, Chitkara University, Punjab, India.  
No external funding was received for this research.
