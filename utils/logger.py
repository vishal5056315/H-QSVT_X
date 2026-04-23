import os, sys, json, time, logging
from pathlib import Path
from datetime import datetime


class HQSVTXLogger:
    """
    Unified logger for H-QSVT-X training and evaluation.
    Writes to both console and log file simultaneously.
    Tracks per-epoch metrics and saves JSON history.
    """

    def __init__(self, log_dir='./results/logs', experiment_name=None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        if experiment_name is None:
            experiment_name = 'hqsvtx_' + datetime.now().strftime('%Y%m%d_%H%M%S')
        self.experiment_name = experiment_name

        log_file = self.log_dir / f'{experiment_name}.log'
        self.logger = logging.getLogger(experiment_name)
        self.logger.setLevel(logging.DEBUG)

        if not self.logger.handlers:
            fh = logging.FileHandler(log_file)
            fh.setLevel(logging.DEBUG)
            ch = logging.StreamHandler(sys.stdout)
            ch.setLevel(logging.INFO)
            fmt = logging.Formatter('%(asctime)s  %(levelname)s  %(message)s',
                                    datefmt='%H:%M:%S')
            fh.setFormatter(fmt)
            ch.setFormatter(fmt)
            self.logger.addHandler(fh)
            self.logger.addHandler(ch)

        self.history    = []
        self.start_time = time.time()
        self.logger.info(f'Experiment: {experiment_name}')
        self.logger.info(f'Log file  : {log_file}')

    def log_config(self, config: dict):
        self.logger.info('CONFIG:')
        for k, v in config.items():
            self.logger.info(f'  {k:<25}: {v}')

    def log_epoch(self, epoch, train_loss, val_loss,
                  train_acc, val_acc, train_f1, val_f1, lr):
        elapsed = time.time() - self.start_time
        record  = {
            'epoch'     : epoch,
            'train_loss': round(train_loss, 4),
            'val_loss'  : round(val_loss,   4),
            'train_acc' : round(train_acc,  2),
            'val_acc'   : round(val_acc,    2),
            'train_f1'  : round(train_f1,   2),
            'val_f1'    : round(val_f1,     2),
            'lr'        : lr,
            'elapsed_s' : round(elapsed,    1),
        }
        self.history.append(record)
        self.logger.info(
            f'Ep[{epoch:>3}] '
            f'loss:{train_loss:.4f}/{val_loss:.4f}  '
            f'acc:{train_acc:.1f}/{val_acc:.1f}%  '
            f'f1:{train_f1:.1f}/{val_f1:.1f}%  '
            f'lr:{lr:.2e}  '
            f't:{elapsed:.0f}s'
        )

    def log_metrics(self, metrics: dict, prefix='TEST'):
        self.logger.info(f'{prefix} RESULTS:')
        for k, v in metrics.items():
            if not isinstance(v, list):
                self.logger.info(f'  {k:<25}: {v}')

    def log_best(self, epoch, val_acc, val_f1):
        self.logger.info(
            f'BEST checkpoint saved — '
            f'epoch={epoch}  acc={val_acc:.2f}%  f1={val_f1:.2f}%'
        )

    def save_history(self):
        out = self.log_dir / f'{self.experiment_name}_history.json'
        with open(out, 'w') as f:
            json.dump(self.history, f, indent=2)
        self.logger.info(f'History saved -> {out}')
        return out

    def info(self, msg):    self.logger.info(msg)
    def warning(self, msg): self.logger.warning(msg)
    def error(self, msg):   self.logger.error(msg)


def get_logger(log_dir='./results/logs', name=None):
    """
    Convenience factory for HQSVTXLogger.
    Called from train_classifier.py and evaluate.py.
    """
    return HQSVTXLogger(log_dir=log_dir, experiment_name=name)
