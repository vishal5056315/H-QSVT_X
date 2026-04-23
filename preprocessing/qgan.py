import torch
import torch.nn as nn
import numpy as np
import pennylane as qml
from scipy.stats import wasserstein_distance


# ════════════════════════════════════════════════════════════════
# Quantum-Inspired Generator  (Eq. 3, Section 3.2.3)
# g_Quantum: I -> latent feature space
# ════════════════════════════════════════════════════════════════

class QuantumGeneratorBlock(nn.Module):
    """
    Quantum-inspired generator block.
    Simulates a parameterised quantum circuit using PennyLane
    executed on classical GPU via default.qubit device.

    Eq. 3:  f_ex = g_Quantum(I)
    Projects histopathological patches into a latent feature
    space where class distribution characteristics are assessed.

    Args:
        n_qubits : number of simulated qubits (default 8)
        n_layers : variational circuit depth  (default 4)
        latent_dim: output feature dimension
    """

    def __init__(self, n_qubits=8, n_layers=4, latent_dim=128):
        super().__init__()
        self.n_qubits  = n_qubits
        self.n_layers  = n_layers
        self.latent_dim = latent_dim

        # Classical pre-projection: image features -> n_qubits
        self.pre_net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Linear(256, n_qubits),
            nn.Tanh(),          # map to [-1,1] for angle encoding
        )

        # PennyLane quantum device (classical simulation)
        dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(dev, interface='torch')
        def circuit(inputs, weights):
            # Amplitude encoding of classical input
            qml.AngleEmbedding(inputs, wires=range(n_qubits),
                               rotation='Y')
            # Variational layers
            qml.StronglyEntanglingLayers(weights,
                                         wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i))
                    for i in range(n_qubits)]

        weight_shape = qml.StronglyEntanglingLayers.shape(
            n_layers=n_layers, n_wires=n_qubits
        )
        self.q_layer = qml.qnn.TorchLayer(
            circuit, {'weights': weight_shape}
        )

        # Classical post-projection: n_qubits -> latent_dim
        self.post_net = nn.Sequential(
            nn.Linear(n_qubits, 256),
            nn.GELU(),
            nn.Linear(256, latent_dim),
        )

    def forward(self, x):
        angles  = self.pre_net(x)        # (B, n_qubits)
        q_out   = self.q_layer(angles)   # (B, n_qubits)
        return self.post_net(q_out)      # (B, latent_dim)


# ════════════════════════════════════════════════════════════════
# Full QGAN Generator
# ════════════════════════════════════════════════════════════════

class QGANGenerator(nn.Module):
    """
    Full quantum-inspired GAN generator.
    Takes latent noise z and outputs synthetic 224x224 images.
    Used for: optional minority-class synthetic augmentation
    when Imbalance Ratio < 0.7 (Eq. 5).

    Args:
        latent_dim : noise vector dimension (128)
        n_qubits   : simulated qubits (8)
        n_layers   : variational circuit depth (4)
        img_channels: output channels (3 for RGB)
    """

    def __init__(self, latent_dim=128, n_qubits=8,
                 n_layers=4, img_channels=3):
        super().__init__()
        self.latent_dim = latent_dim

        self.q_block = QuantumGeneratorBlock(
            n_qubits=n_qubits,
            n_layers=n_layers,
            latent_dim=latent_dim,
        )

        # Classical upsampling decoder: latent -> 224x224x3
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 7 * 7 * 256),
            nn.GELU(),
            nn.Unflatten(1, (256, 7, 7)),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),   # 14x14
            nn.BatchNorm2d(128), nn.GELU(),
            nn.ConvTranspose2d(128, 64,  4, 2, 1),   # 28x28
            nn.BatchNorm2d(64),  nn.GELU(),
            nn.ConvTranspose2d(64,  32,  4, 2, 1),   # 56x56
            nn.BatchNorm2d(32),  nn.GELU(),
            nn.ConvTranspose2d(32,  16,  4, 2, 1),   # 112x112
            nn.BatchNorm2d(16),  nn.GELU(),
            nn.ConvTranspose2d(16,   img_channels,
                               4, 2, 1),              # 224x224
            nn.Tanh(),
        )

    def forward(self, z):
        features = self.q_block(z)   # (B, latent_dim)
        return self.decoder(features) # (B, 3, 224, 224)


# ════════════════════════════════════════════════════════════════
# QGAN Discriminator (WGAN-GP)
# ════════════════════════════════════════════════════════════════

class QGANDiscriminator(nn.Module):
    """
    PatchGAN-style discriminator for WGAN-GP training.
    No sigmoid — outputs raw critic score.
    """

    def __init__(self, img_channels=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_channels, 16,  4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16,  32,  4, 2, 1),
            nn.InstanceNorm2d(32), nn.LeakyReLU(0.2),
            nn.Conv2d(32,  64,  4, 2, 1),
            nn.InstanceNorm2d(64), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128,  4, 2, 1),
            nn.InstanceNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1,   4, 1, 0),
        )

    def forward(self, x):
        return self.net(x).mean([1, 2, 3])


# ════════════════════════════════════════════════════════════════
# Wasserstein Distance  (Eq. 4, Section 3.2.3)
# I_discriminator = W(class_1, class_2)
# ════════════════════════════════════════════════════════════════

def compute_wasserstein_distance(feat1, feat2):
    """
    Eq. 4: I_discriminator = W(class_1, class_2)
    Computes Wasserstein-1 distance between two class
    feature distributions to quantify imbalance.

    Args:
        feat1 : (N, D) numpy array — class 1 features
        feat2 : (M, D) numpy array — class 2 features
    Returns:
        w_dist : float mean Wasserstein distance across dims
    """
    if isinstance(feat1, torch.Tensor):
        feat1 = feat1.detach().cpu().numpy()
    if isinstance(feat2, torch.Tensor):
        feat2 = feat2.detach().cpu().numpy()

    d = feat1.shape[1] if feat1.ndim > 1 else 1
    distances = []
    for i in range(d):
        f1 = feat1[:, i] if feat1.ndim > 1 else feat1
        f2 = feat2[:, i] if feat2.ndim > 1 else feat2
        distances.append(wasserstein_distance(f1, f2))
    return float(np.mean(distances))


# ════════════════════════════════════════════════════════════════
# Imbalance Ratio   (Eq. 5, Section 3.2.3)
# ════════════════════════════════════════════════════════════════

def imbalance_ratio(class_counts):
    """
    Eq. 5: IR = N_minority / N_majority
    If IR < 0.7, QGAN generates synthetic samples.

    Args:
        class_counts : dict {class_name: count}
    Returns:
        ir : float in (0, 1]
    """
    counts = list(class_counts.values())
    return min(counts) / max(counts) if max(counts) > 0 else 0.0


# ════════════════════════════════════════════════════════════════
# WGAN-GP Gradient Penalty
# ════════════════════════════════════════════════════════════════

def gradient_penalty(discriminator, real, fake, device, lambda_gp=10):
    """
    WGAN-GP gradient penalty term.
    Ensures Lipschitz continuity of the discriminator.

    Args:
        discriminator : QGANDiscriminator
        real, fake    : (B, 3, 224, 224) tensors
        lambda_gp     : penalty coefficient (default 10)
    Returns:
        gp : scalar gradient penalty
    """
    B = real.shape[0]
    alpha = torch.rand(B, 1, 1, 1, device=device)
    interp = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_interp = discriminator(interp)
    grad = torch.autograd.grad(
        outputs=d_interp, inputs=interp,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True, retain_graph=True,
    )[0]
    grad_norm = grad.view(B, -1).norm(2, dim=1)
    return lambda_gp * ((grad_norm - 1) ** 2).mean()
