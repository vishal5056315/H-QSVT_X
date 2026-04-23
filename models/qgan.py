import torch
import torch.nn as nn
import numpy as np


# ════════════════════════════════════════════════════════════════
# QGANGenerator  (Eq. 3, Section 3.2.3)
# ════════════════════════════════════════════════════════════════

class QGANGenerator(nn.Module):
    """
    Quantum-inspired GAN Generator.
    Eq. 3: f_ex = g_Quantum(I)

    Projects latent noise z into a latent feature space
    that captures class distribution characteristics.
    Classical simulation — no physical QPU required.

    Args:
        latent_dim   : noise input dimension (128)
        img_channels : output image channels (3)
        img_size     : output spatial size (224)
    """

    def __init__(
        self,
        latent_dim: int = 128,
        img_channels: int = 3,
        img_size: int = 224,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        # Quantum-inspired latent projection
        # Simulates quantum amplitude encoding via normalised MLP
        self.quantum_proj = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),     # mimics quantum state normalisation
            nn.GELU(),
            nn.Linear(256, latent_dim),
            nn.Tanh(),
        )

        # Classical upsampling decoder: latent -> 224x224x3
        self.init_size = img_size // 32          # 7
        self.fc        = nn.Linear(latent_dim, 256 * self.init_size ** 2)

        self.decoder = nn.Sequential(
            nn.BatchNorm2d(256),
            # 7x7 -> 14x14
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            # 14x14 -> 28x28
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64,  3, padding=1), nn.BatchNorm2d(64),  nn.GELU(),
            # 28x28 -> 56x56
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64,  32,  3, padding=1), nn.BatchNorm2d(32),  nn.GELU(),
            # 56x56 -> 112x112
            nn.Upsample(scale_factor=2),
            nn.Conv2d(32,  16,  3, padding=1), nn.BatchNorm2d(16),  nn.GELU(),
            # 112x112 -> 224x224
            nn.Upsample(scale_factor=2),
            nn.Conv2d(16, img_channels, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z : (B, latent_dim)  noise vector
        Returns:
            img : (B, 3, 224, 224)  synthetic histopathological image
        """
        # Quantum-inspired latent encoding (Eq. 3)
        q_feat = self.quantum_proj(z)                      # (B, latent_dim)
        out    = self.fc(q_feat)                           # (B, 256*7*7)
        out    = out.view(out.size(0), 256,
                          self.init_size, self.init_size)  # (B, 256, 7, 7)
        return self.decoder(out)                           # (B, 3, 224, 224)


# ════════════════════════════════════════════════════════════════
# QGANDiscriminator  (WGAN-GP, Section 3.2.3)
# ════════════════════════════════════════════════════════════════

class QGANDiscriminator(nn.Module):
    """
    WGAN-GP Discriminator (critic) for QGAN training.
    No sigmoid — outputs raw scalar critic score.
    Uses InstanceNorm (not BatchNorm) per WGAN-GP convention.

    Eq. 4: I_discriminator = W(class_1, class_2)
    The Wasserstein distance between class distributions.
    """

    def __init__(self, img_channels: int = 3, img_size: int = 224):
        super().__init__()

        def disc_block(in_ch, out_ch, stride=2, norm=True):
            layers = [nn.Conv2d(in_ch, out_ch, 4, stride, 1)]
            if norm:
                layers.append(nn.InstanceNorm2d(out_ch, affine=True))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *disc_block(img_channels, 16,  norm=False),  # 224->112
            *disc_block(16,  32),                         # 112->56
            *disc_block(32,  64),                         # 56->28
            *disc_block(64,  128),                        # 28->14
            *disc_block(128, 256),                        # 14->7
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, 3, 224, 224)
        Returns:
            score : (B,)  Wasserstein critic score
        """
        return self.net(x).squeeze(1)


# ════════════════════════════════════════════════════════════════
# Utility: Gradient Penalty  (WGAN-GP)
# ════════════════════════════════════════════════════════════════

def gradient_penalty(
    discriminator: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    device: torch.device,
    lambda_gp: float = 10.0,
) -> torch.Tensor:
    """
    WGAN-GP gradient penalty.
    Enforces Lipschitz constraint on the discriminator.
    """
    B     = real.size(0)
    alpha = torch.rand(B, 1, 1, 1, device=device)
    interp = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_interp = discriminator(interp)
    grad = torch.autograd.grad(
        outputs=d_interp,
        inputs=interp,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
    )[0]
    grad_norm = grad.view(B, -1).norm(2, dim=1)
    return lambda_gp * ((grad_norm - 1) ** 2).mean()


# ════════════════════════════════════════════════════════════════
# Utility: Imbalance Ratio  (Eq. 5)
# ════════════════════════════════════════════════════════════════

def imbalance_ratio(class_counts: dict) -> float:
    """
    Eq. 5: IR = N_minority / N_majority
    If IR < 0.7 → trigger synthetic generation.
    """
    counts = list(class_counts.values())
    return min(counts) / max(counts) if max(counts) > 0 else 0.0