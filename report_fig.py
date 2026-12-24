"""Report figures 3 and 4. Four selected cases, distinct from the fold-wide metrics."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import PROC, RUNS, TEST_FOLD
from generative import METHODS
from train_gen import load_cond
from viz_gen import load

TEXTS = ["sinus rhythm; normal ECG.",
         "sinus rhythm; inferior myocardial infarction; abnormal QRS.",
         "sinus rhythm; complete left bundle branch block.",
         "atrial fibrillation."]
NAMES = ["Normal ECG", "Inferior MI", "Complete LBBB", "Atrial fibrillation"]
LEADS = {1: "II", 6: "V1"}


def gen(run, idx, steps, w):
    net, ga, _ = load(run, "ema")
    _, C = load_cond(ga["cond"])
    torch.manual_seed(0)
    c = torch.from_numpy(C[idx]).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        g = METHODS[ga["method"]]().sample(net, c, (len(idx), 12, 1000), steps=steps, w=w)
    return g.float().cpu().numpy()


def plot(steps, w):
    meta, _ = load_cond("onehot")
    te = meta[meta.fold == TEST_FOLD]
    idx = [int(te.index[te.text == t][0]) for t in TEXTS]
    st = np.load(f"{PROC}/stats.npz")
    mu, sd = st[st.files[0]].reshape(12, 1), st[st.files[1]].reshape(12, 1)
    X = np.load(f"{PROC}/X.npy", mmap_mode="r")
    with np.load(f"{RUNS}/sssd_ecg/samples.npz") as sssd:
        pos = {int(j): k for k, j in enumerate(sssd["idx"])}
        baseline = sssd["G"][[pos[i] for i in idx]]
    cols = [("Real", np.stack([X[i] for i in idx]), "k"),
            (f"FM (ours, {steps} steps)", gen("fm_pubmedbert", idx, steps, w), "tab:red"),
            (f"DDPM ({steps} steps)", gen("ddpm_pubmedbert", idx, steps, w), "tab:blue"),
            ("SSSD-ECG (200 steps)", baseline, "tab:green")]
    plt.rcParams["font.family"] = "serif"
    fig, ax = plt.subplots(len(idx), len(cols), figsize=(15, 8.4), sharex=True)
    tt = np.arange(1000) / 100
    for r in range(len(idx)):
        for c, (tag, S, color) in enumerate(cols):
            a = ax[r, c]
            sig = S[r] * sd + mu
            for k, (l, name) in enumerate(LEADS.items()):
                off = -2.5 * k
                a.plot(tt, sig[l] + off, lw=0.6, color=color)
                if c == 0:
                    a.text(-0.3, off, name, ha="right", va="center", fontsize=9)
            a.set_yticks([]); a.set_ylim(-4.5, 2.5)
            for s in ("top", "right", "left"):
                a.spines[s].set_visible(False)
            if r == 0:
                a.set_title(tag, fontsize=12)
            if c == 0:
                a.set_ylabel(NAMES[r], fontsize=11, labelpad=22)
    for a in ax[-1]:
        a.set_xlabel("Time (s)", fontsize=10)
    fig.tight_layout()
    out = Path(RUNS) / f"report_waveforms_s{steps}_w{w}.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, nargs="+", default=[50, 200])
    parser.add_argument("--w", type=float, default=1.0)
    args = parser.parse_args()
    for steps in args.steps:
        plot(steps, args.w)
