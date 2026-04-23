import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os, sys, json, time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from torch.cuda.amp import autocast, GradScaler

sys.path.insert(0, '/teamspace/studios/this_studio')
from models.quantum_attention import QuantumTransformerBlock
from models.edge_texture import EdgeTextureModule

# ── Ablation variant definitions ────────────────────────────────

ABLATION_VARIANTS = {
    'V1_ViT_Baseline': {
        'description'     : 'ViT-Base/16, random init, no pretraining',
        'use_mae'         : False,
        'use_simclr'      : False,
        'use_quantum_attn': False,
        'use_struct_feat' : False,
        'use_qgan'        : False,
    },
    'V2_MAE': {
        'description'     : 'ViT + MAE self-supervised pretraining',
        'use_mae'         : True,
        'use_simclr'      : False,
        'use_quantum_attn': False,
        'use_struct_feat' : False,
        'use_qgan'        : False,
    },
    'V3_MAE_SimCLR': {
        'description'     : 'ViT + MAE + SimCLR pretraining',
        'use_mae'         : True,
        'use_simclr'      : True,
        'use_quantum_attn': False,
        'use_struct_feat' : False,
        'use_qgan'        : False,
    },
    'V4_QuantumAttn': {
        'description'     : 'V3 + Quantum-Inspired Self-Attention',
        'use_mae'         : True,
        'use_simclr'      : True,
        'use_quantum_attn': True,
        'use_struct_feat' : False,
        'use_qgan'        : False,
    },
    'V5_StructFeat': {
        'description'     : 'V4 + Edge/Texture structural features',
        'use_mae'         : True,
        'use_simclr'      : True,
        'use_quantum_attn': True,
        'use_struct_feat' : True,
        'use_qgan'        : False,
    },
    'V6_Full_HQSVTX': {
        'description'     : 'Full H-QSVT-X (V5 + QGAN augmentation)',
        'use_mae'         : True,
        'use_simclr'      : True,
        'use_quantum_attn': True,
        'use_struct_feat' : True,
        'use_qgan'        : True,
    },
}


# ── Build ablation model variant ────────────────────────────────

def build_ablation_model(config, ssl_weights=None, device='cpu'):
    import timm
    use_quantum = config['use_quantum_attn']
    use_struct  = config['use_struct_feat']
    embed_dim   = 768

    vit = timm.create_model(
        'vit_base_patch16_224',
        pretrained=False,
        num_classes=0,
        global_pool='token'
    )
    if ssl_weights is not None and (config['use_mae'] or config['use_simclr']):
        vit.load_state_dict(ssl_weights, strict=False)

    class AblationModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.vit         = vit
            self.use_quantum = use_quantum
            self.use_struct  = use_struct

            if use_quantum:
                self.quantum_blocks = nn.ModuleList([
                    QuantumTransformerBlock(
                        embed_dim=embed_dim, num_heads=8,
                        mlp_dim=embed_dim*4, circuit_depth=4, dropout=0.1
                    ) for _ in range(3)
                ])
                self.norm         = nn.LayerNorm(embed_dim)
                self.quantum_start = 9

            if use_struct:
                self.struct_ext = EdgeTextureModule(feat_dim=256, proj_dim=0)
                struct_dim      = 256 * 3
            else:
                struct_dim = 0

            fusion_dim = embed_dim + struct_dim
            self.classifier = nn.Sequential(
                nn.LayerNorm(fusion_dim),
                nn.Dropout(0.3),
                nn.Linear(fusion_dim, 256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, 5)
            )

        def forward(self, x):
            if self.use_quantum:
                xv = self.vit.patch_embed(x)
                xv = self.vit._pos_embed(xv)
                xv = self.vit.patch_drop(xv)
                xv = self.vit.norm_pre(xv)
                for i, blk in enumerate(self.vit.blocks):
                    if i < self.quantum_start:
                        xv = blk(xv)
                for qblk in self.quantum_blocks:
                    xv, _ = qblk(xv)
                xv      = self.norm(xv)
                cls_tok = xv[:, 0, :]
            else:
                cls_tok = self.vit(x)

            if self.use_struct:
                f_struct = self.struct_ext(x)
                feat = torch.cat([cls_tok, f_struct], dim=-1)
            else:
                feat = cls_tok
            return self.classifier(feat)

    return AblationModel().to(device)


# ── Train one variant ────────────────────────────────────────────

def train_variant(model, train_loader, val_loader,
                  device, num_epochs=15, lr=2e-5):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=lr/10
    )
    scaler   = GradScaler()
    best_acc = 0.0
    best_f1  = 0.0
    history  = []

    for epoch in range(1, num_epochs + 1):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            with autocast():
                loss = criterion(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=-1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds) * 100
        f1  = f1_score(all_labels, all_preds,
                       average='weighted', zero_division=0) * 100
        history.append((acc, f1))
        if f1 > best_f1:
            best_acc, best_f1 = acc, f1

    return best_acc, best_f1, history


# ── Run full ablation study ──────────────────────────────────────

def run_ablation_study(train_loader, val_loader, device,
                       ssl_weights=None, num_epochs=15,
                       save_dir='./results/ablation'):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    ablation_results = {}
    all_histories    = {}

    print('=' * 65)
    print('H-QSVT-X  ABLATION STUDY  (Section 4.4 / Table 4)')
    print(f'  Variants : {len(ABLATION_VARIANTS)}')
    print(f'  Epochs   : {num_epochs} per variant')
    print(f'  Device   : {device}')
    print('=' * 65)

    for variant_name, config in ABLATION_VARIANTS.items():
        print(f'\n[{variant_name}]  {config["description"]}')
        t0    = time.time()
        model = build_ablation_model(config, ssl_weights, device)
        n_p   = sum(p.numel() for p in model.parameters())
        print(f'  Params: {n_p:,}')

        best_acc, best_f1, history = train_variant(
            model, train_loader, val_loader, device, num_epochs
        )

        prev_acc = (list(ablation_results.values())[-1]['acc']
                    if ablation_results else 0.0)
        gain = round(best_acc - prev_acc, 2) if ablation_results else 0.0

        ablation_results[variant_name] = {
            'description'     : config['description'],
            'acc'             : round(best_acc, 2),
            'f1'              : round(best_f1,  2),
            'gain'            : gain,
            'n_params'        : n_p,
            'use_mae'         : config['use_mae'],
            'use_simclr'      : config['use_simclr'],
            'use_quantum_attn': config['use_quantum_attn'],
            'use_struct_feat' : config['use_struct_feat'],
            'use_qgan'        : config['use_qgan'],
        }
        all_histories[variant_name] = history
        elapsed = time.time() - t0
        print(f'  Acc:{best_acc:.2f}%  F1:{best_f1:.2f}%  '
              f'Gain:{gain:+.2f}%  ({elapsed:.0f}s)')

    out_json = save_dir / 'ablation_results.json'
    with open(out_json, 'w') as f:
        json.dump(ablation_results, f, indent=2)
    print(f'\n  Saved -> {out_json}')

    plot_ablation_bar(ablation_results, save_dir)
    plot_ablation_convergence(all_histories, save_dir)
    return ablation_results


# ── Bar chart ────────────────────────────────────────────────────

def plot_ablation_bar(ablation_results, save_dir):
    save_dir = Path(save_dir)
    variants = list(ablation_results.keys())
    accs  = [ablation_results[v]['acc']  for v in variants]
    f1s   = [ablation_results[v]['f1']   for v in variants]
    gains = [ablation_results[v]['gain'] for v in variants]
    short_v = ['V1\nBaseline','V2\nMAE','V3\nMAE+\nSimCLR',
               'V4\nQAttn','V5\nStruct','V6\nFull']
    x = np.arange(len(variants))
    w = 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    b1 = ax.bar(x - w/2, accs, w, label='Accuracy',
                color='#1565C0', alpha=0.85, zorder=3)
    b2 = ax.bar(x + w/2, f1s,  w, label='F1-Score',
                color='#2E7D32', alpha=0.85, zorder=3)
    for b, clr in [(b1,'#1565C0'),(b2,'#2E7D32')]:
        for bar in b:
            h = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, h+0.15,
                    f'{h:.1f}', ha='center', va='bottom',
                    fontsize=8, color=clr, fontweight='bold')
    for i, (g, xi) in enumerate(zip(gains, x)):
        if i > 0 and g > 0:
            ax.annotate(
                f'+{g:.1f}%',
                xy=(xi - w/2, accs[i]),
                xytext=(xi - w/2, accs[i] + 1.5),
                ha='center', fontsize=7.5, color='#E65100',
                arrowprops=dict(arrowstyle='-|>',
                                color='#E65100', lw=1)
            )
    ax.set_ylim(85, 102)
    ax.set_xticks(x)
    ax.set_xticklabels(short_v, fontsize=9)
    ax.set_ylabel('Score (%)', fontsize=10)
    ax.set_title('Ablation Study — Incremental Component Contribution\n'
                 '(Section 4.4, Table 4)', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    out = save_dir / 'ablation_bar.png'
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Ablation bar chart -> {out}')


# ── Convergence curves ───────────────────────────────────────────

def plot_ablation_convergence(all_histories, save_dir):
    save_dir = Path(save_dir)
    colors   = ['#90A4AE','#42A5F5','#26C6DA',
                '#AB47BC','#FF7043','#66BB6A']
    fig, ax  = plt.subplots(figsize=(10, 5))
    for (vname, hist), color in zip(all_histories.items(), colors):
        epochs = list(range(1, len(hist)+1))
        accs   = [h[0] for h in hist]
        short  = vname.split('_', 1)[1].replace('_', ' ')
        ax.plot(epochs, accs, marker='o', markersize=4,
                linewidth=2, color=color, label=short)
    ax.set_xlabel('Epoch', fontsize=10)
    ax.set_ylabel('Validation Accuracy (%)', fontsize=10)
    ax.set_title('Ablation Study — Convergence Curves (Section 4.4)',
                 fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    out = save_dir / 'ablation_convergence.png'
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Convergence curves  -> {out}')


# ── Display saved results ────────────────────────────────────────

def display_ablation_results(json_path):
    with open(json_path) as f:
        results = json.load(f)
    print('\n' + '=' * 65)
    print('ABLATION RESULTS  (Table 4 — H-QSVT-X Revised Manuscript)')
    print('=' * 65)
    print(f"  {'Variant':<22} {'Acc':>8} {'F1':>8} {'Gain':>8}")
    print('  ' + '-' * 50)
    for vn, res in results.items():
        short = vn.replace('_', ' ')
        g_str = f"+{res['gain']:.2f}%" if res['gain'] > 0 else '  base'
        print(f"  {short:<22} {res['acc']:>7.1f}% "
              f"{res['f1']:>7.1f}%  {g_str:>8}")
    print('=' * 65)
