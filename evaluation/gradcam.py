import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2

sys.path.insert(0, '/teamspace/studios/this_studio')


# ════════════════════════════════════════════════════════════════
# 1.  Grad-CAM Engine
#     Section 3.6 — Equations 19-22
# ════════════════════════════════════════════════════════════════

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for ViT.
    Section 3.6  (Equations 19-22)

    Eq. 19: alpha_k^c = (1/Z) * sum_ij [ dS^c / dA_ij^k ]
    Eq. 20: L_GradCAM = ReLU( sum_k [ alpha_k^c * A^k ] )
    Eq. 21: Coverage  = |{p : L(p) > tau}| / |P|
    Eq. 22: Confidence gain = P(y|X,M) - P(y|X)

    For ViT, uses the last quantum transformer block LayerNorm
    as the target layer, with patch tokens as spatial activations.

    Args:
        model      : HQSVTX instance
        target_layer: nn.Module  (last quantum block norm)
    """

    def __init__(self, model, target_layer):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self._hooks       = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self._hooks.append(
            self.target_layer.register_forward_hook(forward_hook)
        )
        self._hooks.append(
            self.target_layer.register_full_backward_hook(backward_hook)
        )

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def generate(self, input_tensor, class_idx=None):
        """
        Generate Grad-CAM heatmap for one image.

        Args:
            input_tensor : (1, 3, 224, 224) normalised image
            class_idx    : target class (None = predicted class)

        Returns:
            cam          : (224, 224) numpy heatmap in [0, 1]
            pred_class   : int predicted class index
            pred_prob    : float confidence
        """
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)

        logits = self.model(input_tensor)
        probs  = F.softmax(logits, dim=-1)

        pred_class = logits.argmax(dim=-1).item()
        pred_prob  = probs[0, pred_class].item()

        if class_idx is None:
            class_idx = pred_class

        # Eq. 19: Backprop w.r.t. target class score
        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward()

        # Activations and gradients: (1, N, D)
        # N = 197 (1 CLS + 196 patches), D = 768
        A = self.activations  # (1, 197, 768)
        G = self.gradients    # (1, 197, 768)

        # Strip CLS token -> patch tokens only (196)
        A_patches = A[0, 1:, :]   # (196, 768)
        G_patches = G[0, 1:, :]   # (196, 768)

        # Eq. 19: alpha_k = global average pool of gradients over spatial dim
        alpha = G_patches.mean(dim=0)   # (768,)

        # Eq. 20: weighted sum + ReLU
        cam_flat = F.relu((A_patches * alpha).sum(dim=-1))  # (196,)

        # Reshape to 14x14 patch grid
        cam_2d = cam_flat.reshape(14, 14).cpu().numpy()     # (14, 14)

        # Normalise to [0, 1]
        if cam_2d.max() > cam_2d.min():
            cam_2d = (cam_2d - cam_2d.min()) / (cam_2d.max() - cam_2d.min())
        else:
            cam_2d = np.zeros_like(cam_2d)

        # Upsample to 224x224
        cam_224 = cv2.resize(cam_2d, (224, 224),
                             interpolation=cv2.INTER_LINEAR)
        return cam_224, pred_class, pred_prob


# ════════════════════════════════════════════════════════════════
# 2.  Coverage Score  (Eq. 21)
# ════════════════════════════════════════════════════════════════

def compute_coverage(cam, tau=0.5):
    """
    Eq. 21: Coverage = |{p : L(p) > tau}| / |P|

    Fraction of image pixels activated above threshold tau.
    Target (Table 2): Coverage = 78.3% at tau=0.5

    Args:
        cam : (H, W) normalised heatmap in [0, 1]
        tau : threshold (default 0.5)
    Returns:
        coverage : float in [0, 1]
    """
    return float((cam > tau).sum()) / cam.size


# ════════════════════════════════════════════════════════════════
# 3.  Confidence Gain  (Eq. 22)
# ════════════════════════════════════════════════════════════════

def compute_confidence_gain(model, input_tensor,
                             cam, tau=0.5, device='cpu'):
    """
    Eq. 22: Confidence Gain = P(y|X, M) - P(y|X)

    M = binary mask from cam > tau
    Measures how much the Grad-CAM region drives the prediction.
    Target (Table 2): Mean confidence gain = 0.127

    Args:
        model        : HQSVTX
        input_tensor : (1, 3, 224, 224)
        cam          : (224, 224) heatmap
        tau          : threshold
        device       : cuda / cpu
    Returns:
        gain : float confidence gain
    """
    model.eval()
    with torch.no_grad():
        # P(y|X) — full image confidence
        logits_full  = model(input_tensor.to(device))
        prob_full    = F.softmax(logits_full, dim=-1)
        pred_cls     = logits_full.argmax(dim=-1).item()
        conf_full    = prob_full[0, pred_cls].item()

        # P(y|X, M) — masked image confidence
        mask = torch.tensor(cam > tau,
                            dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        mask = mask.to(device)  # (1, 1, 224, 224)

        masked_img   = input_tensor.to(device) * mask
        logits_mask  = model(masked_img)
        prob_mask    = F.softmax(logits_mask, dim=-1)
        conf_mask    = prob_mask[0, pred_cls].item()

    gain = conf_mask - conf_full
    return gain


# ════════════════════════════════════════════════════════════════
# 4.  Overlay Visualisation
# ════════════════════════════════════════════════════════════════

def overlay_cam_on_image(image_np, cam, alpha=0.45, colormap='jet'):
    """
    Overlay Grad-CAM heatmap on original image.

    Args:
        image_np  : (H, W, 3) uint8 RGB image
        cam       : (H, W) normalised heatmap in [0, 1]
        alpha     : blending factor for heatmap
        colormap  : matplotlib colormap name
    Returns:
        overlay : (H, W, 3) uint8 blended image
    """
    cmap    = plt.get_cmap(colormap)
    heatmap = (cmap(cam)[:, :, :3] * 255).astype(np.uint8)
    overlay = ((1 - alpha) * image_np +
               alpha * heatmap).astype(np.uint8)
    return overlay


def denormalize(tensor, mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)):
    """
    Convert normalised tensor back to uint8 numpy image.
    Args:
        tensor : (1, 3, H, W) or (3, H, W)
    Returns:
        img_np : (H, W, 3) uint8
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    t = tensor.clone().cpu()
    for c, (m, s) in enumerate(zip(mean, std)):
        t[c] = t[c] * s + m
    t = t.clamp(0, 1)
    return (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


# ════════════════════════════════════════════════════════════════
# 5.  Batch Grad-CAM Grid  (Figure 8)
# ════════════════════════════════════════════════════════════════

def plot_gradcam_grid(model, images, labels, device,
                      class_names, save_dir,
                      n_samples=5, tau=0.5):
    """
    Generate Figure 8: grid of original / Grad-CAM / overlay.
    One row per sample. Columns: original | heatmap | overlay.

    Also computes and prints:
        - Coverage score  (Eq. 21)
        - Confidence gain (Eq. 22)

    Args:
        model       : HQSVTX (eval mode)
        images      : (N, 3, 224, 224) tensor
        labels      : (N,) int tensor
        device      : cuda / cpu
        class_names : list of 5 class names
        save_dir    : Path
        n_samples   : rows in the figure (default 5)
        tau         : coverage threshold (default 0.5)
    """
    save_dir    = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    target_layer = model.get_last_encoder_block()
    grad_cam     = GradCAM(model, target_layer)

    n_samples = min(n_samples, images.shape[0])
    fig, axes = plt.subplots(n_samples, 3,
                             figsize=(10, 3.2 * n_samples))
    if n_samples == 1:
        axes = axes[np.newaxis, :]

    col_titles = ['Original', 'Grad-CAM Heatmap', 'Overlay']
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11, fontweight='bold')

    coverages = []
    conf_gains = []

    print(f'Generating Grad-CAM for {n_samples} samples...')
    print(f"{'Sample':<8} {'True':<20} {'Pred':<20} "
          f"{'Conf':>6} {'Coverage':>10} {'Gain':>8}")
    print('-' * 76)

    for i in range(n_samples):
        img_t  = images[i:i+1].to(device)
        true_l = labels[i].item()

        # Generate CAM
        cam, pred_cls, pred_prob = grad_cam.generate(img_t)

        # Coverage (Eq. 21)
        cov  = compute_coverage(cam, tau=tau)
        coverages.append(cov)

        # Confidence gain (Eq. 22)
        gain = compute_confidence_gain(model, img_t, cam,
                                        tau=tau, device=device)
        conf_gains.append(gain)

        # Denormalise for display
        img_np  = denormalize(img_t)
        overlay = overlay_cam_on_image(img_np, cam)

        true_name = class_names[true_l]
        pred_name = class_names[pred_cls]
        correct   = true_l == pred_cls
        border_c  = '#2E7D32' if correct else '#C62828'

        # Plot
        axes[i, 0].imshow(img_np)
        axes[i, 0].set_ylabel(
            f'True: {true_name}\nPred: {pred_name}\n'
            f'Conf: {pred_prob:.3f}',
            fontsize=7.5
        )
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(border_c)
                sp.set_linewidth(2)

        hmap_disp = plt.get_cmap('jet')(cam)[:, :, :3]
        axes[i, 1].imshow(hmap_disp)
        axes[i, 1].set_title(
            f'Cov:{cov*100:.1f}%  Gain:{gain:+.3f}',
            fontsize=7.5
        )
        axes[i, 2].imshow(overlay)

        print(f'{i+1:<8} {true_name:<20} {pred_name:<20} '
              f'{pred_prob:>6.3f} {cov*100:>9.1f}% {gain:>+8.3f}')

    grad_cam.remove_hooks()

    plt.suptitle(
        'Grad-CAM Explainability  (Section 3.6, Figure 8)\n'
        f'Coverage threshold tau={tau}   '
        f'Mean Coverage:{np.mean(coverages)*100:.1f}%   '
        f'Mean Gain:{np.mean(conf_gains):+.3f}',
        fontsize=10, y=1.01
    )
    plt.tight_layout()
    out = save_dir / 'gradcam_grid.png'
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()

    mean_cov  = float(np.mean(coverages))  * 100
    mean_gain = float(np.mean(conf_gains))

    print('-' * 76)
    print(f'Mean Coverage  (Eq.21) : {mean_cov:.2f}%  (target: 78.3%)')
    print(f'Mean Conf Gain (Eq.22) : {mean_gain:+.4f}  (target: +0.127)')
    print(f'Figure saved -> {out}')

    return mean_cov, mean_gain


# ════════════════════════════════════════════════════════════════
# 6.  Per-Class Grad-CAM Summary  (Table 2)
# ════════════════════════════════════════════════════════════════

def gradcam_class_summary(model, test_loader, device,
                           class_names, save_dir,
                           tau=0.5, n_per_class=30):
    """
    Compute mean Coverage and Confidence Gain per class.
    Matches Table 2 of revised manuscript.

    Args:
        model         : HQSVTX
        test_loader   : DataLoader
        device        : cuda / cpu
        class_names   : list of 5 class names
        save_dir      : Path
        tau           : coverage threshold
        n_per_class   : samples per class to evaluate (30)
    Returns:
        summary : dict {class_name: {coverage, conf_gain}}
    """
    save_dir     = Path(save_dir)
    target_layer = model.get_last_encoder_block()
    grad_cam     = GradCAM(model, target_layer)

    class_data = {i: [] for i in range(len(class_names))}

    print('Computing per-class Grad-CAM summary...')
    for imgs, lbls in test_loader:
        if all(len(v) >= n_per_class for v in class_data.values()):
            break
        for j in range(imgs.shape[0]):
            lbl = lbls[j].item()
            if len(class_data[lbl]) < n_per_class:
                class_data[lbl].append(imgs[j:j+1])

    summary = {}
    for cls_idx, img_list in class_data.items():
        covs, gains = [], []
        for img_t in img_list:
            img_t = img_t.to(device)
            cam, _, _ = grad_cam.generate(img_t)
            cov  = compute_coverage(cam, tau=tau)
            gain = compute_confidence_gain(model, img_t, cam,
                                            tau=tau, device=device)
            covs.append(cov)
            gains.append(gain)

        cls_name = class_names[cls_idx]
        summary[cls_name] = {
            'coverage'   : round(float(np.mean(covs))  * 100, 2),
            'conf_gain'  : round(float(np.mean(gains)), 4),
            'n_samples'  : len(covs),
        }

    grad_cam.remove_hooks()

    # Print Table 2
    print('\n' + '=' * 60)
    print('GRAD-CAM SUMMARY  (Table 2 — Section 3.6)')
    print('=' * 60)
    print(f"  {'Class':<30} {'Coverage':>10} {'Conf Gain':>11}")
    print('  ' + '-' * 55)
    for cls_name, vals in summary.items():
        print(f"  {cls_name:<30} "
              f"{vals['coverage']:>9.2f}%  "
              f"{vals['conf_gain']:>+10.4f}")
    overall_cov  = np.mean([v['coverage']  for v in summary.values()])
    overall_gain = np.mean([v['conf_gain'] for v in summary.values()])
    print('  ' + '-' * 55)
    print(f"  {'Mean (all classes)':<30} "
          f"{overall_cov:>9.2f}%  "
          f"{overall_gain:>+10.4f}")
    print(f"  Target (Table 2)       : 78.30%  +0.1270")
    print('=' * 60)

    # Save
    import json
    out_json = save_dir / 'gradcam_summary.json'
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'  Saved -> {out_json}')

    return summary


# ════════════════════════════════════════════════════════════════
# 7.  Single Image Grad-CAM Utility
# ════════════════════════════════════════════════════════════════

def visualize_single(model, image_tensor, true_label,
                     class_names, device, save_path=None):
    """
    Quick single-image Grad-CAM visualisation.
    Useful for debugging and paper figure generation.
    """
    target_layer = model.get_last_encoder_block()
    grad_cam     = GradCAM(model, target_layer)

    img_t = image_tensor.unsqueeze(0).to(device)
    cam, pred_cls, pred_prob = grad_cam.generate(img_t)

    img_np  = denormalize(img_t)
    overlay = overlay_cam_on_image(img_np, cam)
    cov     = compute_coverage(cam)
    gain    = compute_confidence_gain(model, img_t, cam, device=device)

    grad_cam.remove_hooks()

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    axes[0].imshow(img_np)
    axes[0].set_title('Original', fontsize=10)
    hmap_disp = plt.get_cmap('jet')(cam)[:, :, :3]
    axes[1].imshow(hmap_disp)
    axes[1].set_title(f'Grad-CAM  Coverage:{cov*100:.1f}%', fontsize=10)
    axes[2].imshow(overlay)
    axes[2].set_title(f'Overlay  Gain:{gain:+.3f}', fontsize=10)

    true_name = class_names[true_label]
    pred_name = class_names[pred_cls]
    correct   = true_label == pred_cls
    status    = 'CORRECT' if correct else 'INCORRECT'
    fig.suptitle(
        f'True: {true_name}   Pred: {pred_name} ({pred_prob:.3f})   {status}',
        fontsize=10
    )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Saved -> {save_path}')
    plt.close()
    return cam, cov, gain
