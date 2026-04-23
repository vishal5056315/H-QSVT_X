"""
training/train_classifier.py

H-QSVT-X: Main Supervised Training Loop
Section 3.7 — Training Configuration

Training strategy (Section 3.7):
    Phase 1 (Epochs 1-10) : Frozen backbone, train classifier + quantum blocks only
    Phase 2 (Epochs 11-30): Full model unfreeze, end-to-end fine-tuning

Hyperparameters (Section 3.7):
    Optimizer  : AdamW, lr=2e-5 (phase1), lr=5e-6 (phase2)
    Scheduler  : CosineAnnealingLR
    Epochs     : 30 total
    Batch size : 32
    Dropout    : 0.3
    Weight decay: 1e-4

Target metrics (Table 3):
    Accuracy  : 98.4%
    Precision : 98.1%
    Recall    : 97.8%
    F1-Score  : 98.0%
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import sys
import json
import time
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    confusion_matrix, classification_report
)
from torch.cuda.amp import autocast, GradScaler

sys.path.insert(0, "/teamspace/studios/this_studio")
from models.hqsvtx import build_hqsvtx


# ════════════════════════════════════════════════════════════════
# 1.  Metrics Computation
# ════════════════════════════════════════════════════════════════

def compute_metrics(all_preds, all_labels, class_names):
    """
    Compute accuracy, precision, recall, F1 per epoch.
    Matches Table 3 metrics in manuscript.
    """
    acc  = accuracy_score(all_labels, all_preds) * 100
    prec = precision_score(all_labels, all_preds,
                           average="weighted", zero_division=0) * 100
    rec  = recall_score(all_labels, all_preds,
                        average="weighted", zero_division=0) * 100
    f1   = f1_score(all_labels, all_preds,
                    average="weighted", zero_division=0) * 100
    return {"accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1}


# ════════════════════════════════════════════════════════════════
# 2.  Single Epoch — Train
# ════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, optimizer, criterion,
                    scaler, device, epoch):
    model.train()
    total_loss  = 0.0
    all_preds   = []
    all_labels  = []
    num_batches = 0

    for imgs, labels in loader:
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        with autocast():
            logits = model(imgs)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        preds = logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        total_loss  += loss.item()
        num_batches += 1

    avg_loss = total_loss / num_batches
    metrics  = compute_metrics(all_preds, all_labels, None)
    return avg_loss, metrics


# ════════════════════════════════════════════════════════════════
# 3.  Single Epoch — Validate
# ════════════════════════════════════════════════════════════════

def validate(model, loader, criterion, device):
    model.eval()
    total_loss  = 0.0
    all_preds   = []
    all_labels  = []
    num_batches = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs   = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with autocast():
                logits = model(imgs)
                loss   = criterion(logits, labels)

            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total_loss  += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches
    metrics  = compute_metrics(all_preds, all_labels, None)
    return avg_loss, metrics, all_preds, all_labels


# ════════════════════════════════════════════════════════════════
# 4.  Main Training Function
# ════════════════════════════════════════════════════════════════

def train_hqsvtx(
    train_loader,
    val_loader,
    device,
    pretrained_weights=None,
    num_epochs=30,
    phase1_epochs=10,
    lr_phase1=2e-5,
    lr_phase2=5e-6,
    weight_decay=1e-4,
    label_smoothing=0.1,
    save_dir="./results/checkpoints",
    class_names=None
):
    """
    Full H-QSVT-X supervised training with two-phase strategy.

    Phase 1 (epochs 1-10):
        Freeze ViT backbone, train only quantum blocks + classifier
        lr = 2e-5, allows fast adaptation without catastrophic forgetting

    Phase 2 (epochs 11-30):
        Unfreeze full model, end-to-end fine-tuning
        lr = 5e-6, cosine annealing to convergence

    Args:
        train_loader      : DataLoader (3500 images, batch=32)
        val_loader        : DataLoader (500 images)
        device            : cuda / cpu
        pretrained_weights: MAE+SimCLR encoder weights (dict)
        num_epochs        : 30
        phase1_epochs     : 10
        lr_phase1         : 2e-5
        lr_phase2         : 5e-6
        weight_decay      : 1e-4
        label_smoothing   : 0.1
        save_dir          : checkpoint directory
        class_names       : list of 5 class names

    Returns:
        model       : trained HQSVTX
        history     : dict of per-epoch metrics
    """
    if class_names is None:
        class_names = ["colon_aca","colon_n",
                        "lung_aca","lung_n","lung_scc"]

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Build model
    print("Building H-QSVT-X model...")
    model = build_hqsvtx(
        pretrained_weights=pretrained_weights,
        device=device
    )

    # Loss: CrossEntropy with label smoothing (Section 3.7)
    criterion = nn.CrossEntropyLoss(
        label_smoothing=label_smoothing
    ).to(device)

    scaler = GradScaler()

    # History tracking
    history = {
        "train_loss":[], "val_loss":[],
        "train_acc" :[], "val_acc" :[],
        "train_f1"  :[], "val_f1"  :[],
        "train_prec":[], "val_prec":[],
        "train_rec" :[], "val_rec" :[],
        "lr"        :[]
    }

    best_val_f1   = 0.0
    best_val_acc  = 0.0
    best_epoch    = 0

    print("=" * 65)
    print("H-QSVT-X SUPERVISED TRAINING  (Section 3.7)")
    print(f"  Total epochs    : {num_epochs}")
    print(f"  Phase 1         : epochs 1-{phase1_epochs}  lr={lr_phase1}")
    print(f"  Phase 2         : epochs {phase1_epochs+1}-{num_epochs}  lr={lr_phase2}")
    print(f"  Label smoothing : {label_smoothing}")
    print(f"  Weight decay    : {weight_decay}")
    print(f"  Device          : {device}")
    print("=" * 65)

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        # ── Phase transition ─────────────────────────────
        if epoch == 1:
            print("\nPHASE 1: Frozen backbone — training quantum blocks + classifier")
            model.freeze_backbone()
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=lr_phase1, weight_decay=weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=phase1_epochs, eta_min=lr_phase1/10
            )

        elif epoch == phase1_epochs + 1:
            print("\nPHASE 2: Full model — end-to-end fine-tuning")
            model.unfreeze_all()
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=lr_phase2, weight_decay=weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=num_epochs - phase1_epochs,
                eta_min=lr_phase2/10
            )

        # ── Train ────────────────────────────────────────
        train_loss, train_m = train_one_epoch(
            model, train_loader, optimizer,
            criterion, scaler, device, epoch
        )

        # ── Validate ─────────────────────────────────────
        val_loss, val_m, val_preds, val_labels = validate(
            model, val_loader, criterion, device
        )

        scheduler.step()
        elapsed = time.time() - t0
        cur_lr  = optimizer.param_groups[0]["lr"]

        # ── Save history ──────────────────────────────────
        history["train_loss"].append(train_loss)
        history["val_loss"  ].append(val_loss)
        history["train_acc" ].append(train_m["accuracy"])
        history["val_acc"   ].append(val_m["accuracy"])
        history["train_f1"  ].append(train_m["f1"])
        history["val_f1"    ].append(val_m["f1"])
        history["train_prec"].append(train_m["precision"])
        history["val_prec"  ].append(val_m["precision"])
        history["train_rec" ].append(train_m["recall"])
        history["val_rec"   ].append(val_m["recall"])
        history["lr"        ].append(cur_lr)

        # ── Print progress ────────────────────────────────
        print(
            f"Ep[{epoch:>2}/{num_epochs}] "
            f"loss:{train_loss:.4f}/{val_loss:.4f} "
            f"acc:{train_m['accuracy']:.1f}/{val_m['accuracy']:.1f}% "
            f"f1:{train_m['f1']:.1f}/{val_m['f1']:.1f}% "
            f"lr:{cur_lr:.1e} "
            f"t:{elapsed:.0f}s"
        )

        # ── Save best checkpoint ──────────────────────────
        if val_m["f1"] > best_val_f1:
            best_val_f1  = val_m["f1"]
            best_val_acc = val_m["accuracy"]
            best_epoch   = epoch
            torch.save({
                "epoch"        : epoch,
                "model_state"  : model.state_dict(),
                "optimizer"    : optimizer.state_dict(),
                "val_acc"      : val_m["accuracy"],
                "val_f1"       : val_m["f1"],
                "val_precision": val_m["precision"],
                "val_recall"   : val_m["recall"],
                "history"      : history,
            }, save_dir / "best_model.pth")

        # Save latest checkpoint every 5 epochs
        if epoch % 5 == 0:
            torch.save({
                "epoch"      : epoch,
                "model_state": model.state_dict(),
                "history"    : history,
            }, save_dir / f"checkpoint_ep{epoch}.pth")

    # ── Save full history as JSON ─────────────────────────
    with open(save_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # ── Final summary ─────────────────────────────────────
    print("\n" + "=" * 65)
    print("TRAINING COMPLETE")
    print(f"  Best epoch      : {best_epoch}")
    print(f"  Best Val Acc    : {best_val_acc:.2f}%  (target: 98.4%)")
    print(f"  Best Val F1     : {best_val_f1:.2f}%  (target: 98.0%)")
    print(f"  Checkpoint      : {save_dir}/best_model.pth")
    print("=" * 65)

    # Load best weights back into model
    ckpt = torch.load(save_dir / "best_model.pth", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print("  Best model weights loaded.")

    return model, history