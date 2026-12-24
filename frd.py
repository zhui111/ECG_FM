"""Evaluate one set of ECGs with a fixed five-class ResNet1D."""
import numpy as np
import torch
from scipy import linalg

from classifier import evaluate


def frechet(a, b):
    """Squared Fréchet distance of Gaussian fits, using sample covariances."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or min(len(a), len(b)) < 2:
        raise ValueError('Expected two feature matrices of equal width, each with at least two rows')
    delta = a.mean(0) - b.mean(0)
    ca, cb = (np.atleast_2d(np.cov(x, rowvar=False)) for x in (a, b))
    root = linalg.sqrtm(ca @ cb)
    distance = delta @ delta + np.trace(ca + cb) - 2 * np.trace(root).real
    if not np.isfinite(distance) or distance < -1e-5:
        raise ValueError(f'Invalid Fréchet distance: {distance}')
    return max(0.0, float(distance))


@torch.no_grad()
def pooled(clf, signals, bs=1024):
    """ResNet1D.features concatenates temporal mean and max in this order."""
    clf.eval()
    device = next(clf.parameters()).device
    batches = []
    for start in range(0, len(signals), bs):
        x = torch.as_tensor(signals[start:start + bs], dtype=torch.float32, device=device)
        batches.append(clf.features(x).cpu())
    return torch.cat(batches).numpy()


def distances(real, generated, ablation=False):
    if real.shape[1] != 512 or generated.shape[1] != 512:
        raise ValueError('Expected 256 mean and 256 max features from the evaluation ResNet')
    metrics = {'frd': frechet(real[:, :256], generated[:, :256])}
    if ablation:
        metrics['max256'] = frechet(real[:, 256:], generated[:, 256:])
        metrics['concat512'] = frechet(real, generated)
    return metrics


def score(clf, signals, labels, real_features, ablation=False):
    if len(signals) != len(labels) or len(signals) != len(real_features):
        raise ValueError('Mismatched test set sizes')
    auc, f1, aucs, f1s, _ = evaluate(clf, signals, labels)
    return dict(n=len(signals), consist_auc=auc, consist_f1=f1,
                per_class_auc=aucs, per_class_f1=f1s,
                **distances(real_features, pooled(clf, signals), ablation))


def read_samples(path, indices, key='X'):
    """Reject even a permutation of the test rows to avoid incorrect pairings."""
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive['idx'], indices):
            raise ValueError(f'{path}: sample indices do not match the test fold in order')
        signals = archive[key].astype(np.float32, copy=False)
    if signals.shape != (len(indices), 12, 1000) or not np.isfinite(signals).all():
        raise ValueError(f'{path}: invalid ECG shape or non-finite sample')
    return signals
