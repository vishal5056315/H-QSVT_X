import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

CLASS_NAMES  = ['colon_aca','colon_n','lung_aca','lung_n','lung_scc']
SHORT_NAMES  = ['Col-Aca','Col-N','Lun-Aca','Lun-N','Lun-SCC']


# ── Training curves ──────────────────────────────────────────

def plot_training_curves(history, save_dir):
    """
    Plot loss and accuracy curves from training history.
    history keys: train_loss, val_loss, train_acc, val_acc,
                  train_f1, val_f1, lr
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history['train_loss']) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Loss
    axes[0].plot(epochs, history['train_loss'],
                 label='Train', color='#1565C0', lw=2)
    axes[0].plot(epochs, history['val_loss'],
                 label='Val',   color='#C62828', lw=2, linestyle='--')
    axes[0].set_title('Cross-Entropy Loss', fontsize=11)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history['train_acc'],
                 label='Train', color='#2E7D32', lw=2)
    axes[1].plot(epochs, history['val_acc'],
                 label='Val',   color='#E65100', lw=2, linestyle='--')
    axes[1].axhline(y=98.4, color='gray', linestyle=':',
                    lw=1.5, label='Target 98.4%')
    axes[1].set_title('Accuracy (%)', fontsize=11)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # F1-Score
    axes[2].plot(epochs, history['train_f1'],
                 label='Train', color='#6A1B9A', lw=2)
    axes[2].plot(epochs, history['val_f1'],
                 label='Val',   color='#00695C', lw=2, linestyle='--')
    axes[2].axhline(y=98.0, color='gray', linestyle=':',
                    lw=1.5, label='Target 98.0%')
    axes[2].set_title('F1-Score (%)', fontsize=11)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('F1 (%)')
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.suptitle('H-QSVT-X Training Curves (Section 4.1)',
                 fontsize=12, y=1.02)
    plt.tight_layout()
    out = save_dir / 'training_curves.png'
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Training curves -> {out}')


# ── LR schedule plot ─────────────────────────────────────────

def plot_lr_schedule(history, save_dir, phase1_epochs=10):
    """
    Plot learning rate schedule showing Phase 1 / Phase 2 boundary.
    """
    save_dir = Path(save_dir)
    epochs   = list(range(1, len(history['lr']) + 1))

    fig, ax  = plt.subplots(figsize=(8, 3))
    ax.plot(epochs, history['lr'], color='#1565C0', lw=2)
    ax.axvline(x=phase1_epochs + 0.5, color='#C62828',
               linestyle='--', lw=1.5, label='Phase 1/2 boundary')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Cosine Annealing LR Schedule (Section 3.7)')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    out = save_dir / 'lr_schedule.png'
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  LR schedule     -> {out}')


# ── QGAN training curves ─────────────────────────────────────

def plot_qgan_curves(g_losses, d_losses, w_dists, save_dir):
    """
    Plot QGAN training: Generator loss, Discriminator loss,
    Wasserstein distance per epoch.
    Target W-dist (Table 1): 0.043
    """
    save_dir = Path(save_dir)
    epochs   = list(range(1, len(g_losses) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(epochs, g_losses, color='#2E7D32', lw=2)
    axes[0].set_title('Generator Loss  (WGAN-GP)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, d_losses, color='#C62828', lw=2)
    axes[1].set_title('Discriminator Loss  (WGAN-GP)')
    axes[1].set_xlabel('Epoch')
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, w_dists, color='#6A1B9A', lw=2)
    axes[2].axhline(y=0.043, color='gray', linestyle=':',
                    lw=1.5, label='Target 0.043')
    axes[2].set_title('Wasserstein Distance  (Table 1)')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('W-Distance')
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.suptitle('QGAN Training Curves (Section 3.2.3 / Table 1)',
                 fontsize=12)
    plt.tight_layout()
    out = save_dir / 'qgan_training_curves.png'
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  QGAN curves     -> {out}')


# ── Class distribution bar ───────────────────────────────────

def plot_class_distribution(class_counts, save_dir, split='train'):
    """
    Bar chart of sample counts per class per split.
    Visually confirms IR=1.0 (all bars equal height).
    """
    save_dir = Path(save_dir)
    labels   = list(class_counts.keys())
    counts   = list(class_counts.values())
    colors   = ['#1565C0','#2E7D32','#C62828','#E65100','#6A1B9A']

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, counts, color=colors, alpha=0.85)
    for b, cnt in zip(bars, counts):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+5,
                str(cnt), ha='center', fontsize=9)

    ir = min(counts) / max(counts) if max(counts) > 0 else 0
    ax.set_title(
        f'Class Distribution — {split} split   '
        f'Imbalance Ratio: {ir:.3f}  (Eq. 5)',
        fontsize=10
    )
    ax.set_ylabel('Sample Count')
    ax.set_xlabel('Class')
    ax.tick_params(axis='x', rotation=20)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    out = save_dir / f'class_distribution_{split}.png'
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Class dist      -> {out}')
