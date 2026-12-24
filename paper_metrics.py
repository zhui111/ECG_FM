"""FlowECG-paper-style metrics in mV, per lead then averaged. Writes runs/paper_metrics.json."""
import glob, json, os
import numpy as np, torch
from numba import njit, prange
from scipy.signal import welch
from scipy.stats import wasserstein_distance, skew, kurtosis
from config import PROC, RUNS, TEST_FOLD
import pandas as pd


@njit(parallel=True, cache=True)
def dtw_batch(A, B):
    n, L = A.shape
    out = np.empty(n)
    for k in prange(n):
        prev = np.full(L + 1, np.inf); prev[0] = 0.0
        cur = np.empty(L + 1)
        for i in range(1, L + 1):
            cur[0] = np.inf
            for j in range(1, L + 1):
                cur[j] = abs(A[k, i - 1] - B[k, j - 1]) + min(prev[j], cur[j - 1], prev[j - 1])
            prev, cur = cur, prev
        out[k] = prev[L]
    return out


def dtw(G, R):
    return float(dtw_batch(G.reshape(-1, G.shape[-1]).astype(np.float64),
                           R.reshape(-1, R.shape[-1]).astype(np.float64)).mean())


def feats(X):
    f, P = welch(X, fs=100, nperseg=256, axis=-1)
    Xc = X - X.mean(-1, keepdims=True)
    return np.stack([X.mean(-1), X.std(-1), skew(X, axis=-1), kurtosis(X, axis=-1),
                     X.min(-1), X.max(-1), np.ptp(X, -1), np.sqrt((X ** 2).mean(-1)),
                     (np.diff(np.sign(Xc), axis=-1) != 0).mean(-1), np.abs(np.diff(X, axis=-1)).mean(-1),
                     f[P.argmax(-1)], (P * f).sum(-1) / P.sum(-1)], -1)


def wass(G, R):
    fg, fr = feats(G), feats(R)
    return float(np.mean([wasserstein_distance(fg[:, c, j], fr[:, c, j])
                          for c in range(12) for j in range(fg.shape[-1])]))


def spec(G, R):
    pg, pr = welch(G, fs=100, nperseg=256, axis=-1)[1], welch(R, fs=100, nperseg=256, axis=-1)[1]
    w = [np.mean([wasserstein_distance(pg[:, c, b], pr[:, c, b]) for b in range(pg.shape[-1])]) for c in range(12)]
    return float(1 / (1 + np.mean(w)))


def mmd(G, R, sig):
    out = []
    for c in range(12):
        x = torch.from_numpy(G[:, c]).cuda().double(); y = torch.from_numpy(R[:, c]).cuda().double()
        k = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / (2 * sig[c] ** 2))
        out.append(float(k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean()))
    return float(np.mean(out))


if __name__ == "__main__":
    meta = pd.read_csv(f"{PROC}/meta.csv")
    X = np.load(f"{PROC}/X.npy", mmap_mode="r")
    st = np.load(f"{PROC}/stats.npz"); mean, std = st["mean"], st["std"]
    mv = lambda Z: (np.asarray(Z, dtype=np.float32) * std + mean).astype(np.float32)
    te = np.where(meta.fold.values == TEST_FOLD)[0]
    R = mv(X[te])
    rng = np.random.default_rng(0)
    tr = np.sort(rng.choice(np.where(meta.fold.values <= 8)[0], len(te), replace=False))
    sig = [float(torch.cdist(*(torch.from_numpy(R[:1000, c]).cuda(),) * 2).median()) for c in range(12)]
    path = f"{RUNS}/paper_metrics.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    res["_config"] = {"unit": "mV", "dtw": "full DTW, L1 cost, cumulative D(N,M), no window, paired by test record",
                      "wasserstein": "12 per-lead features, 1D W1 per feature/lead, averaged",
                      "spectral": "1/(1+mean W1 between per-bin Welch PSD distributions)",
                      "mmd": "per-lead Gaussian RBF, median bandwidth, biased Eq.7 estimator", "sigma": sig}
    jobs = [("real_train_vs_test", mv(X[tr])), ("gaussian_noise", mv(rng.standard_normal(R.shape)))]
    d = np.load(f"{RUNS}/sssd_ecg/samples.npz"); assert (d["idx"] == te).all()
    jobs.append(("sssd_ecg_s200_w1.0", mv(d["G"])))
    for f in sorted(glob.glob(f"{RUNS}/*/gen/*.npz")):
        d = np.load(f); assert (d["idx"] == te).all()
        jobs.append((os.path.basename(os.path.dirname(os.path.dirname(f))) + "_" + os.path.basename(f)[:-4], mv(d["X"])))
    for name, G in jobs:
        if name in res: continue
        res[name] = {"mmd": mmd(G, R, sig), "dtw": dtw(G, R), "wasserstein": wass(G, R), "spectral_sim": spec(G, R)}
        print(name, {k: round(v, 4) for k, v in res[name].items()}, flush=True)
        json.dump(res, open(path, "w"), indent=1)
