
"""
models/simclr_pretraining.py

H-QSVT-X: SimCLR Contrastive Self-Supervised Pre-Training
Section 3.3.2 — SimCLR Pre-Training

Implements:
    - Stochastic data augmentation pipeline  (two views per image)
    - Projection head MLP (g: h → z)
    - NT-Xent contrastive loss               (Eq. 8)
    - SimCLR training loop
    - Encoder weight extraction for downstream fine-tuning

Achieved targets (Table 2 of manuscript):
    L_SimCLR = 1.24,  Top-1 accuracy = 82.3%

NOTE: SimCLR runs AFTER MAE pre-training.
      The encoder is warm-started with MAE weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import timm
import math
from torch.cuda.amp import autocast, GradScaler


# ════════════════════════════════════════════════════════════════
# 1.  SimCLR Augmentation Pipeline
#     Two stochastic views per image (Section 3.3.2)
# ════════════════════════════════════════════════════════════════

class SimCLRAugmentation(nn.Module):
    """
    Stochastic augmentation pipeline that produces two
    correlated views (v_i, v_j) of the same image.

    Augmentations (Section 3.3.2):
        - Random resized crop (scale 0.2–1.0)
        - Random horizontal flip
        - Color jitter (brightness, contrast, saturation, hue)
        - Random grayscale (p=0.2)
        - Gaussian blur (kernel 0.1–2.0 sigma)
        - Normalization (ImageNet mean/std)

    Args:
        img_size (int): 224
        s        (float): color jitter strength (0.5)
    """

    def __init__(self, img_size=224, s=0.5):
        super().__init__()
        color_jitter = T.ColorJitter(
            brightness=0.8 * s,
            contrast=0.8 * s,
            saturation=0.8 * s,
            hue=0.2 * s
        )

        self.augment = T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.2, 1.0),
                                interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([color_jitter], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.RandomApply([
                T.GaussianBlur(
                    kernel_size=int(0.1 * img_size) | 1,  # must be odd
                    sigma=(0.1, 2.0)
                )
            ], p=0.5),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    def forward(self, x):
        """
        Args:
            x : PIL Image or Tensor (single image)
        Returns:
            view1, view2 : two augmented views of x
        """
        return self.augment(x), self.augment(x)


# ════════════════════════════════════════════════════════════════
# 2.  SimCLR Encoder + Projection Head
# ════════════════════════════════════════════════════════════════

class SimCLREncoder(nn.Module):
    """
    ViT-Base encoder with a 2-layer MLP projection head.

    Architecture:
        f(·) : ViT-Base/16 backbone → h ∈ R^768  (CLS token)
        g(·) : MLP  768 → 2048 → 128             (projection head)

    The projection head is used only during contrastive training.
    It is discarded before downstream fine-tuning — only f(·) weights
    are transferred to H-QSVT-X (Section 3.3.2).

    Args:
        embed_dim    (int): backbone output dim (768)
        proj_dim     (int): projection head hidden dim (2048)
        out_dim      (int): contrastive representation dim (128)
        mae_weights  (dict): pre-trained MAE encoder weights (optional)
    """

    def __init__(self, embed_dim=768, proj_dim=2048,
                 out_dim=128, mae_weights=None):
        super().__init__()

        # ── Backbone: ViT-Base/16 ────────────────────────────
        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=True,
            num_classes=0,
            global_pool="token"     # returns CLS token → (B, 768)
        )

        # Load MAE pre-trained weights if provided
        if mae_weights is not None:
            missing, unexpected = self.backbone.load_state_dict(
                mae_weights, strict=False
            )
            print(f"  MAE weights loaded.")
            print(f"  Missing keys   : {len(missing)}")
            print(f"  Unexpected keys: {len(unexpected)}")

        # ── Projection head g(·): 768 → 2048 → 128 ──────────
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, out_dim, bias=False),
            nn.BatchNorm1d(out_dim),
        )

    def forward(self, x):
        """
        Args:
            x : (B, 3, 224, 224)
        Returns:
            h : (B, 768) — backbone representation
            z : (B, 128) — L2-normalised projection (for NT-Xent)
        """
        h = self.backbone(x)           # (B, 768)  CLS token
        z = self.projector(h)          # (B, 128)
        z = F.normalize(z, p=2, dim=1) # L2-normalise → unit sphere
        return h, z


# ════════════════════════════════════════════════════════════════
# 3.  NT-Xent Loss  (Eq. 8)
# ════════════════════════════════════════════════════════════════

class NTXentLoss(nn.Module):
    """
    Normalised Temperature-scaled Cross-Entropy Loss.

    Eq. (8):
        L_SimCLR = -log(
            exp(sim(z_i, z_j) / τ)
            ─────────────────────────────────────────────
            Σ_{k≠i} exp(sim(z_i, z_k) / τ)
        )

    where sim(u, v) = u·v / (||u|| ||v||)  (cosine similarity)
    and τ = 0.07 (temperature, Section 3.7).

    Args:
        temperature (float): τ = 0.07
        device             : cuda / cpu
    """

    def __init__(self, temperature=0.07, device="cuda"):
        super().__init__()
        self.temperature = temperature
        self.device      = device

    def forward(self, z_i, z_j):
        """
        Args:
            z_i : (B, 128) — L2-normalised projections, view 1
            z_j : (B, 128) — L2-normalised projections, view 2
        Returns:
            loss : scalar NT-Xent loss
        """
        B = z_i.shape[0]

        # Concatenate both views: (2B, 128)
        z = torch.cat([z_i, z_j], dim=0)

        # Cosine similarity matrix: (2B, 2B)
        # z is already L2-normalised so sim = z @ z^T
        sim_matrix = torch.matmul(z, z.T) / self.temperature

        # Mask out self-similarity (diagonal)
        mask_self = torch.eye(2 * B, dtype=torch.bool, device=self.device)
        sim_matrix = sim_matrix.masked_fill(mask_self, float("-inf"))

        # Positive pair indices:
        #   For i in [0..B-1]: positive is at i+B
        #   For i in [B..2B-1]: positive is at i-B
        labels = torch.cat([
            torch.arange(B, 2 * B, device=self.device),
            torch.arange(0, B,     device=self.device)
        ])  # (2B,)

        # Cross-entropy over 2B-1 negatives per sample (Eq. 8)
        loss = F.cross_entropy(sim_matrix, labels)
        return loss


# ════════════════════════════════════════════════════════════════
# 4.  SimCLR Dataset Wrapper
# ════════════════════════════════════════════════════════════════

class SimCLRDataset(torch.utils.data.Dataset):
    """
    Wraps an ImageFolder dataset to return two augmented views
    of each image instead of one.

    Args:
        base_dataset : torchvision.datasets.ImageFolder
        augmentation : SimCLRAugmentation instance
    """

    def __init__(self, base_dataset, augmentation):
        self.base_dataset = base_dataset
        self.augmentation = augmentation

        # Convert all images to PIL for augmentation pipeline
        from torchvision import transforms as T2
        self.to_pil = T2.ToPILImage()

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        # Load image (returns tensor from base_dataset transform)
        img_tensor, label = self.base_dataset[idx]

        # Convert tensor → PIL → two augmented views
        img_pil = self.to_pil(
            (img_tensor * torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
             + torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)).clamp(0, 1)
        )

        view1, view2 = self.augmentation(img_pil)
        return view1, view2, label


# ════════════════════════════════════════════════════════════════
# 5.  SimCLR Training Loop  (Section 3.7)
# ════════════════════════════════════════════════════════════════

def train_simclr(encoder, train_loader, device,
                 num_epochs=100, lr=3e-4,
                 temperature=0.07, weight_decay=1e-6):
    """
    SimCLR contrastive pre-training loop.

    Hyperparameters (Section 3.7):
        - Optimizer    : Adam, lr=3e-4, weight_decay=1e-6
        - Temperature  : τ = 0.07
        - Epochs       : 100
        - Projection   : 768 → 2048 → 128
        - Batch size   : 32

    Args:
        encoder      : SimCLREncoder (with MAE weights if available)
        train_loader : DataLoader returning (view1, view2, labels)
                       Use SimCLRDataset + DataLoader for this
        device       : cuda / cpu
        num_epochs   : 100
        lr           : 3e-4
        temperature  : 0.07
        weight_decay : 1e-6
    Returns:
        backbone_weights : state dict of trained ViT backbone
        loss_history     : list of per-epoch average loss
    """
    encoder  = encoder.to(device)
    criterion = NTXentLoss(temperature=temperature, device=device)

    optimizer = torch.optim.Adam(
        encoder.parameters(), lr=lr, weight_decay=weight_decay
    )

    # Cosine annealing scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

    scaler = GradScaler()

    loss_history = []
    best_loss    = float("inf")
    best_weights = None

    print("=" * 55)
    print("SimCLR PRE-TRAINING  (Section 3.3.2)")
    print(f"  Epochs      : {num_epochs}")
    print(f"  LR          : {lr}")
    print(f"  Temperature : {temperature}")
    print(f"  Device      : {device}")
    print("=" * 55)

    for epoch in range(1, num_epochs + 1):
        encoder.train()
        epoch_loss  = 0.0
        num_batches = 0

        for batch in train_loader:
            # SimCLRDataset returns (view1, view2, label)
            if len(batch) == 3:
                view1, view2, _ = batch
            else:
                # fallback: standard loader returns (img, label)
                view1, _ = batch
                view2 = view1   # degenerate case for debugging only

            view1 = view1.to(device, non_blocking=True)
            view2 = view2.to(device, non_blocking=True)

            optimizer.zero_grad()

            with autocast():
                _, z_i = encoder(view1)   # (B, 128)
                _, z_j = encoder(view2)   # (B, 128)
                loss   = criterion(z_i, z_j)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss  += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches
        loss_history.append(avg_loss)
        scheduler.step()

        if avg_loss < best_loss:
            best_loss    = avg_loss
            best_weights = {
                k: v.cpu().clone()
                for k, v in encoder.backbone.state_dict().items()
            }

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch [{epoch:>3}/{num_epochs}]  "
                  f"NT-Xent: {avg_loss:.4f}  "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}  "
                  f"Best: {best_loss:.4f}")

    print(f"\n✅ SimCLR pre-training complete.")
    print(f"   Best NT-Xent loss  : {best_loss:.4f}")
    print(f"   Target (manuscript): 1.24")
    print(f"   Backbone weights ready for H-QSVT-X fine-tuning.")
    return best_weights, loss_history
