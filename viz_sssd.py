"""Plot real vs SSSD-ECG samples (from sssd_eval.py samples.npz), same test picks as viz_gen.py.
python viz_sssd.py"""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PROC, RUNS, TEST_FOLD
from viz_gen import LEADS

meta = pd.read_csv(f"{PROC}/meta.csv")
st = np.load(f"{PROC}/stats.npz"); mu, sd = st[st.files[0]], st[st.files[1]]
s = np.load(f"{RUNS}/sssd_ecg/samples.npz"); G, idx = s["G"], s["idx"]
rng = np.random.default_rng(0)
te = np.where(meta.fold == TEST_FOLD)[0]
picks, seen = [], set()
for i in rng.permutation(te):
    if meta.text[i] not in seen:
        seen.add(meta.text[i]); picks.append(i)
    if len(picks) == 4:
        break
pos = {v: k for k, v in enumerate(idx)}
X = np.load(f"{PROC}/X.npy", mmap_mode="r")
den = lambda x: x * sd.reshape(12, 1) + mu.reshape(12, 1)
fig, ax = plt.subplots(12, 8, figsize=(20, 15), sharex=True)
tt = np.arange(1000) / 100
for k, i in enumerate(picks):
    for col, (sig, tag) in enumerate([(den(np.asarray(X[i])), "real"), (den(G[pos[i]]), "gen")]):
        for l in range(12):
            a = ax[l, 2 * k + col]
            a.plot(tt, sig[l], lw=0.6, color="k" if tag == "real" else "tab:green")
            a.set_yticks([])
            if col == 0:
                a.set_ylabel(LEADS[l], rotation=0, fontsize=7)
        ax[0, 2 * k + col].set_title(tag + "\n" + textwrap.fill(meta.text[i], 30), fontsize=7)
fig.suptitle("sssd_ecg (official weights) | 200 steps, no CFG")
fig.tight_layout()
out = f"{RUNS}/sssd_ecg/viz_s200_w1.0.png"
fig.savefig(out, dpi=110); print("saved", out)
