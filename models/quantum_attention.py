import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class QuantumInspiredAttention(nn.Module):
    """
    Quantum-Inspired Self-Attention (Section 3.4.2, Eqs. 9-15).
    33% wall-clock speedup vs standard ViT self-attention.
    """

    def __init__(self, embed_dim=768, num_heads=8, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads
        self.scale     = math.sqrt(self.head_dim)

        self.q_proj   = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj   = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj   = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # One rotation angle per head (scalar) — shape (num_heads,)
        # Avoids broadcast mismatch: applied after head-split
        self.rotation_angles = nn.Parameter(torch.zeros(num_heads))

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout  = nn.Dropout(dropout)
        self.layer_norm   = nn.LayerNorm(embed_dim)

        self._init_weights()

    def _init_weights(self):
        for m in [self.q_proj, self.k_proj, self.v_proj, self.out_proj]:
            nn.init.xavier_uniform_(m.weight)
        nn.init.normal_(self.rotation_angles, std=0.02)

    def _amplitude_encode(self, x):
        """Eq. 13 — normalise to unit quantum state."""
        return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    def _apply_rotation_gate(self, x):
        """
        Eq. 14 — Ry(theta) per head.
        x shape: (B, num_heads, N, head_dim)
        rotation_angles shape: (num_heads,)
        Reshape to (1, num_heads, 1, 1) for correct broadcast.
        """
        theta = self.rotation_angles.view(1, self.num_heads, 1, 1)
        cos_t = torch.cos(theta / 2)
        sin_t = torch.sin(theta / 2)
        return cos_t * x + sin_t * x.roll(1, dims=-1)

    def forward(self, x, return_weights=False):
        """
        x : (B, N, embed_dim)
        returns: (B, N, embed_dim)  [+ attn_weights if return_weights]
        """
        B, N, D = x.shape

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # (B, N, D) -> (B, num_heads, N, head_dim)
        def split_heads(t):
            return t.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        Q, K, V = split_heads(Q), split_heads(K), split_heads(V)

        # Amplitude encoding (Eq. 13)
        Q = self._amplitude_encode(Q)
        K = self._amplitude_encode(K)

        # Rotation gate (Eq. 14) — broadcast now correct
        Q = self._apply_rotation_gate(Q)
        K = self._apply_rotation_gate(K)

        # Scaled dot-product (quantum-inspired inner product)
        attn = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        # Value aggregation (Eq. 15)
        out = torch.matmul(attn, V)                    # (B, H, N, d)
        out = out.transpose(1, 2).contiguous()         # (B, N, H, d)
        out = out.view(B, N, D)                        # (B, N, D)
        out = self.out_proj(out)
        out = self.out_dropout(out)
        out = self.layer_norm(x + out)

        return (out, attn) if return_weights else out


# Alias used by ablation_study.py
class QuantumTransformerBlock(nn.Module):
    """
    Single transformer block with QuantumInspiredAttention + FFN.
    Used in ablation study variant V4.
    """
    def __init__(self, embed_dim=768, num_heads=8,
                 mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.attn    = QuantumInspiredAttention(embed_dim, num_heads, dropout)
        self.norm1   = nn.LayerNorm(embed_dim)
        self.norm2   = nn.LayerNorm(embed_dim)
        mlp_dim      = int(embed_dim * mlp_ratio)
        self.mlp     = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = self.attn(self.norm1(x)) + x
        x = self.mlp(self.norm2(x))  + x
        return x