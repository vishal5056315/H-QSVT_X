import torch
import torch.nn as nn
import timm
from models.quantum_attention import QuantumInspiredAttention
from models.edge_texture import EdgeTextureModule


class HQSVTXModel(nn.Module):
    """
    H-QSVT-X Full Pipeline (Section 3, Figure 4).
    ViT + Quantum-Inspired Attention + Edge/Texture + Classifier.
    """

    def __init__(self, num_classes=5, embed_dim=768,
                 num_heads=8, pretrained=True, dropout=0.3):
        super().__init__()
        self.embed_dim = embed_dim

        # ViT backbone — remove classification head
        self.vit = timm.create_model(
            "vit_base_patch16_224",
            pretrained=pretrained,
            num_classes=0,
        )

        # Quantum-Inspired Self-Attention (replaces last ViT attn block)
        self.q_attention = QuantumInspiredAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
        )

        # Edge + Texture branch
        self.edge_texture = EdgeTextureModule(feature_dim=512)

        # Fusion classifier head
        # ViT CLS token (768) + edge/texture (512) = 1280
        fusion_dim = embed_dim + 512
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        """x: (B, 3, 224, 224) -> logits: (B, num_classes)"""
        # 1. ViT features
        vit_feats    = self.vit.forward_features(x)   # (B, 197, 768)
        patch_tokens = vit_feats[:, 1:, :]            # (B, 196, 768)

        # 2. Quantum-Inspired Attention on patches
        q_out  = self.q_attention(patch_tokens)        # (B, 196, 768)
        q_feat = q_out.mean(dim=1)                     # (B, 768)

        # 3. Edge + Texture features
        et_feat = self.edge_texture(x)                 # (B, 512)

        # 4. Fuse and classify
        fused  = torch.cat([q_feat, et_feat], dim=1)  # (B, 1280)
        return self.classifier(fused)                  # (B, num_classes)

    def get_attention_weights(self, x):
        """Return attention weights for Grad-CAM."""
        vit_feats    = self.vit.forward_features(x)
        patch_tokens = vit_feats[:, 1:, :]
        _, weights   = self.q_attention(patch_tokens, return_weights=True)
        return weights


def build_hqsvtx(num_classes=5, pretrained=True,
                 embed_dim=768, num_heads=8, dropout=0.3):
    """
    Factory function — imported by train_classifier.py,
    evaluate.py, ablation_study.py.

    Usage:
        from models.hqsvtx import build_hqsvtx
        model = build_hqsvtx(num_classes=5, pretrained=True)
    """
    return HQSVTXModel(
        num_classes=num_classes,
        embed_dim=embed_dim,
        num_heads=num_heads,
        pretrained=pretrained,
        dropout=dropout,
    )