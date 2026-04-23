import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score,
    matthews_corrcoef
)
from sklearn.preprocessing import label_binarize


CLASS_NAMES = ['colon_aca','colon_n','lung_aca','lung_n','lung_scc']


# ── Core metric functions ────────────────────────────────────

def compute_all_metrics(preds, labels, class_names=None):
    """
    Compute full metric suite matching Table 3 in manuscript.

    Returns:
        metrics : dict with keys
            accuracy, precision, recall, f1, mcc,
            per_class_precision, per_class_recall, per_class_f1
    """
    if class_names is None:
        class_names = CLASS_NAMES

    acc  = accuracy_score(labels, preds) * 100
    prec = precision_score(labels, preds,
               average='weighted', zero_division=0) * 100
    rec  = recall_score(labels, preds,
               average='weighted', zero_division=0) * 100
    f1   = f1_score(labels, preds,
               average='weighted', zero_division=0) * 100
    mcc  = matthews_corrcoef(labels, preds)

    per_prec = precision_score(labels, preds,
                   average=None, zero_division=0) * 100
    per_rec  = recall_score(labels, preds,
                   average=None, zero_division=0) * 100
    per_f1   = f1_score(labels, preds,
                   average=None, zero_division=0) * 100

    return {
        'accuracy'          : round(acc,  2),
        'precision'         : round(prec, 2),
        'recall'            : round(rec,  2),
        'f1'                : round(f1,   2),
        'mcc'               : round(float(mcc), 4),
        'per_class_precision': [round(float(v),2) for v in per_prec],
        'per_class_recall'  : [round(float(v),2) for v in per_rec],
        'per_class_f1'      : [round(float(v),2) for v in per_f1],
        'class_names'       : class_names,
    }


def compute_auc_roc(labels, probs, n_classes=5):
    """
    Multi-class AUC-ROC (one-vs-rest, weighted average).
    Target (Table 3): AUC = 0.997
    """
    y_bin = label_binarize(labels, classes=list(range(n_classes)))
    try:
        auc = roc_auc_score(y_bin, probs,
                            multi_class='ovr',
                            average='weighted')
        return round(float(auc), 4)
    except Exception:
        return 0.0


def specificity_per_class(cm):
    """
    Specificity = TN / (TN + FP) per class.
    Computed from confusion matrix.
    Matches Table 3 specificity column.
    """
    n = cm.shape[0]
    specs = []
    for i in range(n):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specs.append(round(float(spec) * 100, 2))
    return specs


def print_metric_table(metrics, auc=None, cm=None):
    """
    Pretty-print Table 3 style metric report.
    """
    class_names = metrics.get('class_names', CLASS_NAMES)
    specs = specificity_per_class(np.array(cm)) if cm is not None else None

    print('\n' + '=' * 70)
    print('PERFORMANCE METRICS  (Table 3 — H-QSVT-X)')
    print('=' * 70)
    print(f"  {'Class':<30} {'Prec':>7} {'Rec':>7} "
          f"{'F1':>7} {'Spec':>8}")
    print('  ' + '-' * 65)
    for i, cls in enumerate(class_names):
        sp = f"{specs[i]:>7.1f}%" if specs else '      -'
        print(
            f"  {cls:<30}"
            f" {metrics['per_class_precision'][i]:>6.1f}%"
            f" {metrics['per_class_recall'][i]:>6.1f}%"
            f" {metrics['per_class_f1'][i]:>6.1f}%"
            f" {sp}"
        )
    print('  ' + '-' * 65)
    print(f"  {'Weighted Average':<30}"
          f" {metrics['precision']:>6.1f}%"
          f" {metrics['recall']:>6.1f}%"
          f" {metrics['f1']:>6.1f}%")
    print(f"\n  Overall Accuracy : {metrics['accuracy']:.2f}%"
          f"  (target: 98.40%)")
    print(f"  MCC              : {metrics['mcc']:.4f}")
    if auc is not None:
        print(f"  AUC-ROC          : {auc:.4f}  (target: 0.997)")
    print('=' * 70)


def compare_models(results_dict):
    """
    Print Table 6 style comparison table.

    Args:
        results_dict : dict { model_name: {accuracy, precision,
                                           recall, f1} }
    """
    print('\n' + '=' * 68)
    print('MODEL COMPARISON  (Table 6 — Section 4.4)')
    print('=' * 68)
    print(f"  {'Model':<28} {'Acc':>8} {'Prec':>8} "
          f"{'Rec':>8} {'F1':>8}")
    print('  ' + '-' * 64)
    for name, m in results_dict.items():
        print(
            f"  {name:<28}"
            f" {m['accuracy']:>7.2f}%"
            f" {m['precision']:>7.2f}%"
            f" {m['recall']:>7.2f}%"
            f" {m['f1']:>7.2f}%"
        )
    print('=' * 68)


def imbalance_ratio(class_counts):
    """
    Eq. 5: IR = N_minority / N_majority.
    Wrapper for use in utils.
    """
    counts = list(class_counts.values())
    return min(counts) / max(counts) if max(counts) > 0 else 0.0
