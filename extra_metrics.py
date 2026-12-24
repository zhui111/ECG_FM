"""DTW / Wasserstein / MMD / spectral similarity of generated vs real test ECGs (z-scored space).
Writes runs/extra_metrics.json; does not touch eval.json."""
import glob, json, os
import numpy as np, torch
from numba import njit, prange
from scipy.signal import welch
from scipy.stats import wasserstein_distance
from config import PROC, RUNS, TEST_FOLD
import pandas as pd

WIN = 100  # Sakoe-Chiba band, 1 s at 100 Hz


@njit(parallel=True, cache=True)
def dtw_batch(A, B, win):
    n, L = A.shape
    out = np.empty(n)
    for k in prange(n):
        D = np.full((L + 1, L + 1), np.inf); D[0, 0] = 0.0
        for i in range(1, L + 1):
            for j in range(max(1, i - win), min(L, i + win) + 1):
                c = abs(A[k, i - 1] - B[k, j - 1])
                D[i, j] = c + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
        out[k] = D[L, L] / L
    return out


def dtw(G, R):
    return float(dtw_batch(G.reshape(-1, G.shape[-1]).astype(np.float64),
                           R.reshape(-1, R.shape[-1]).astype(np.float64), WIN).mean())


def wass(G, R):
    return float(np.mean([wasserstein_distance(G[:, l].ravel(), R[:, l].ravel()) for l in range(12)]))


def mmd(G, R, sigma):
    x = torch.from_numpy(G.reshape(len(G), -1)).cuda().float()
    y = torch.from_numpy(R.reshape(len(R), -1)).cuda().float()
    k = lambda a, b: sum(torch.exp(-torch.cdist(a, b) ** 2 / (2 * (sigma * f) ** 2)) for f in (0.5, 1, 2, 4))
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    n, m = len(x), len(y)
    v = (kxx.sum() - kxx.trace()) / (n * (n - 1)) + (kyy.sum() - kyy.trace()) / (m * (m - 1)) - 2 * kxy.mean()
    return float(v)


def psd(X):
    return welch(X, fs=100, nperseg=256, axis=-1)[1]


def spec(G, R):
    pg, pr = np.log(psd(G) + 1e-8), np.log(psd(R) + 1e-8)
    pg -= pg.mean(-1, keepdims=True); pr -= pr.mean(-1, keepdims=True)
    cos = (pg * pr).sum(-1) / (np.linalg.norm(pg, axis=-1) * np.linalg.norm(pr, axis=-1))
    return float(cos.mean())


def all_metrics(G, R, sigma):
    return {"dtw": dtw(G, R), "wasserstein": wass(G, R), "mmd": mmd(G, R, sigma), "spectral_sim": spec(G, R)}


if __name__ == "__main__":
    meta = pd.read_csv(f"{PROC}/meta.csv")
    X = np.load(f"{PROC}/X.npy", mmap_mode="r")
    te = np.where(meta.fold.values == TEST_FOLD)[0]
    R = np.asarray(X[te], dtype=np.float32)
    rng = np.random.default_rng(0)
    tr = np.sort(rng.choice(np.where(meta.fold.values <= 8)[0], len(te), replace=False))
    sub = torch.from_numpy(R.reshape(len(R), -1)[:1000]).cuda()
    sigma = float(torch.cdist(sub, sub).median())
    path = f"{RUNS}/extra_metrics.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    res["_config"] = {"space": "per-lead z-score", "dtw_window": WIN, "mmd_sigma_median": sigma, "mmd_bandwidths": "median x 0.5,1,2,4",
                      "welch_nperseg": 256, "pairing": "same test-record condition"}
    jobs = [("real_train_vs_test", np.asarray(X[tr], dtype=np.float32)),
            ("gaussian_noise", rng.standard_normal(R.shape).astype(np.float32))]
    d = np.load(f"{RUNS}/sssd_ecg/samples.npz"); assert (d["idx"] == te).all()
    jobs.append(("sssd_ecg_s200_w1.0", d["G"]))
    for f in sorted(glob.glob(f"{RUNS}/*/gen/*.npz")):
        d = np.load(f); assert (d["idx"] == te).all()
        name = os.path.basename(os.path.dirname(os.path.dirname(f))) + "_" + os.path.basename(f)[:-4]
        jobs.append((name, d["X"].astype(np.float32)))
    for name, G in jobs:
        if name in res: continue
        res[name] = all_metrics(G, R, sigma)
        print(name, {k: round(v, 4) for k, v in res[name].items()}, flush=True)
        json.dump(res, open(path, "w"), indent=1)
