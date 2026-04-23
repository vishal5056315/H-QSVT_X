import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class EdgeTextureModule(nn.Module):
    """
    Edge Detection (depth-aware Canny, Eqs. 16-17)
    + Texture Extraction (LBP, Eq. 18) via learnable CNN proxy.

    Full OpenCV Canny is not differentiable, so we use a
    learnable Sobel-initialised CNN to approximate Canny edges
    and a depthwise conv to capture LBP-like texture patterns.

    Args:
        feature_dim : output feature dimension (default 512)
    """

    def __init__(self, feature_dim: int = 512):
        super().__init__()
        self.feature_dim = feature_dim

        # ── Edge branch (Sobel-initialised, Eqs. 16-17) ──────────
        # Horizontal + vertical Sobel filters
        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
            dtype=torch.float32
        ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)       # (3, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
            dtype=torch.float32
        ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)       # (3, 1, 3, 3)

        # Learnable Sobel (fine-tuned during training)
        self.sobel_x = nn.Parameter(sobel_x, requires_grad=True)
        self.sobel_y = nn.Parameter(sobel_y, requires_grad=True)

        # Edge feature encoder
        self.edge_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.GELU(),
            nn.AdaptiveAvgPool2d(4),                  # (B, 64, 4, 4)
        )

        # ── Texture branch (LBP proxy, Eq. 18) ───────────────────
        # Depthwise conv with multiple offsets mimics LBP neighborhoods
        self.texture_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, groups=1),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, padding=2, dilation=2),
            nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.GELU(),
            nn.AdaptiveAvgPool2d(4),                  # (B, 64, 4, 4)
        )

        # ── Fusion MLP ────────────────────────────────────────────
        # 64*4*4 (edge) + 64*4*4 (texture) = 2048 -> feature_dim
        self.fusion = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4 + 64 * 4 * 4, 1024),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(1024, feature_dim),
            nn.LayerNorm(feature_dim),
        )

    def compute_gradient_magnitude(self, x: torch.Tensor) -> torch.Tensor:
        """
        Eq. 16: Gradient Magnitude = sqrt( (alpha*Ix)^2 + (alpha*Iy)^2 )
        Differentiable Sobel via parameter tensors.
        """
        Ix = F.conv2d(x, self.sobel_x, padding=1, groups=3)
        Iy = F.conv2d(x, self.sobel_y, padding=1, groups=3)
        return torch.sqrt(Ix ** 2 + Iy ** 2 + 1e-6)    # Eq. 17

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, 3, 224, 224)  normalised RGB images
        Returns:
            features : (B, feature_dim)
        """
        # Edge magnitude map (Eq. 16/17)
        grad_mag = self.compute_gradient_magnitude(x)   # (B, 3, 224, 224)

        # Encode edges
        edge_feat = self.edge_encoder(grad_mag)          # (B, 64, 4, 4)

        # Encode texture (LBP proxy, Eq. 18)
        tex_feat  = self.texture_encoder(x)              # (B, 64, 4, 4)

        # Concatenate and fuse
        combined  = torch.cat([
            edge_feat.flatten(1),                        # (B, 1024)
            tex_feat.flatten(1),                         # (B, 1024)
        ], dim=1)                                        # (B, 2048)

        # Pass through fusion MLP (skip Flatten since already flat)
        out = combined
        for layer in list(self.fusion.children())[1:]:
            out = layer(out)
        return out

# ── Aliases — backward compatibility with older script versions ──
EdgeTextureExtractor = EdgeTextureModule
EdgeTextureNet       = EdgeTextureModule
EdgeTextureNetwork   = EdgeTextureModule
