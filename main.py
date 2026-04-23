#!/usr/bin/env python3
"""
main.py — H-QSVT-X Master Pipeline Runner
Runs all 7 steps of the H-QSVT-X training pipeline in sequence.

Usage:
    python main.py --all                  # Run full pipeline
    python main.py --step prepare         # Step 1 only
    python main.py --step qgan            # Step 2 only
    python main.py --step ssl             # Step 3 only
    python main.py --step train           # Step 4 only
    python main.py --step evaluate        # Step 5 only
    python main.py --step ablation        # Step 6 only
    python main.py --step gradcam         # Step 7 only
"""

import argparse, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).parent

STEPS = {
    'prepare' : ('data/prepare_dataset.py',
                 '--raw_root ./data/lc25000 --out_root ./data/processed'),
    'qgan'    : ('training/train_qgan.py',
                 '--data_dir ./data/processed/train '
                 '--epochs 100 --save_dir ./results/qgan'),
    'ssl'     : ('training/train_ssl.py',
                 '--data_dir ./data/processed/train '
                 '--epochs 50 --save_dir ./results/ssl'),
    'train'   : ('training/train_classifier.py',
                 '--data_dir ./data/processed '
                 '--ssl_weights ./results/ssl/best_ssl_encoder.pth '
                 '--epochs 30 --save_dir ./results/classifier'),
    'evaluate': ('evaluation/evaluate.py',
                 '--data_dir ./data/processed/test '
                 '--checkpoint ./results/classifier/best_model.pth '
                 '--save_dir ./results/evaluation'),
    'ablation': ('evaluation/ablation_study.py',
                 '--data_dir ./data/processed '
                 '--save_dir ./results/ablation'),
    'gradcam' : ('evaluation/gradcam.py',
                 '--data_dir ./data/processed/test '
                 '--checkpoint ./results/classifier/best_model.pth '
                 '--save_dir ./results/gradcam'),
}

BANNER = """
╔══════════════════════════════════════════════════════════╗
║        H-QSVT-X  —  Hybrid Quantum-Classical ViT        ║
║   Lung & Colon Cancer Histopathological Classification   ║
╚══════════════════════════════════════════════════════════╝
"""


def run_step(name, script, args_str):
    print(f'\n{"="*60}')
    print(f'  STEP: {name.upper()}  ->  {script}')
    print(f'{"="*60}')
    t0  = time.time()
    cmd = [sys.executable, str(ROOT / script)] + args_str.split()
    result = subprocess.run(cmd, cwd=str(ROOT))
    elapsed = time.time() - t0
    status  = '✅ DONE' if result.returncode == 0 else '❌ FAILED'
    print(f'\n{status}: {name}  ({elapsed:.1f}s)')
    if result.returncode != 0:
        print(f'  Script exited with code {result.returncode}. Fix and re-run.')
        sys.exit(result.returncode)
    return elapsed


def main():
    print(BANNER)

    parser = argparse.ArgumentParser(
        description='H-QSVT-X Pipeline Runner'
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--all',  action='store_true',
                       help='Run the full 7-step pipeline')
    group.add_argument('--step', choices=STEPS.keys(),
                       help='Run one specific step')
    args = parser.parse_args()

    if args.all:
        steps_to_run = list(STEPS.items())
    else:
        steps_to_run = [(args.step, STEPS[args.step])]

    total_start = time.time()
    summary     = []

    for name, (script, arg_str) in steps_to_run:
        elapsed = run_step(name, script, arg_str)
        summary.append((name, elapsed))

    print('\n' + '='*60)
    print('  PIPELINE COMPLETE — Summary')
    print('='*60)
    for name, t in summary:
        print(f'  ✅  {name:<12}  {t:>7.1f}s')
    print(f'  Total elapsed: {time.time()-total_start:.1f}s')
    print('='*60)
    print('  Results saved in: ./results/')
    print('='*60)


if __name__ == '__main__':
    main()
