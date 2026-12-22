"""Plot real vs generated 12-lead ECGs for a few test texts.
python viz_gen.py --run fm_pubmedbert --steps 50 --w 2.0 [--ckpt last]"""
import argparse
import json
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import PROC, RUNS, TEST_FOLD
from generative import METHODS
from models import DiT1D
from train_gen import load_cond

LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']


def load(run, ckpt):
    a = json.load(open(f'{RUNS}/{run}/args.json'))
    s = torch.load(f'{RUNS}/{run}/{ckpt}.pt', map_location='cuda')
    net = DiT1D(a['cond_dim'], hidden=a['hidden'], depth=a['depth'], heads=a['hidden'] // 64).cuda()
    net.load_state_dict(s['ema']); net.eval()
    return net, a, s.get('step', a['steps'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--ckpt', default='last')
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--w', type=float, default=2.0)
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    net, ga, step = load(a.run, a.ckpt)
    meta, C = load_cond(ga['cond'])
    st = np.load(f'{PROC}/stats.npz')
    mu, sd = st[st.files[0]], st[st.files[1]]
    rng = np.random.default_rng(a.seed)
    te = np.where(meta.fold == TEST_FOLD)[0]
    picks, seen = [], set()
    for i in rng.permutation(te):
        t = meta.text[i]
        if t not in seen:
            seen.add(t); picks.append(i)
        if len(picks) == a.n:
            break
    X = np.load(f'{PROC}/X.npy', mmap_mode='r')
    torch.manual_seed(a.seed)
    c = torch.from_numpy(C[picks]).cuda()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        g = METHODS[ga['method']]().sample(net, c, (len(picks), 12, 1000), steps=a.steps, w=a.w)
    g = g.float().cpu().numpy()
    den = lambda x: x * sd.reshape(12, 1) + mu.reshape(12, 1)
    fig, ax = plt.subplots(12, 2 * a.n, figsize=(5 * a.n, 15), sharex=True)
    tt = np.arange(1000) / 100
    for k, i in enumerate(picks):
        for col, (sig, tag) in enumerate([(den(np.asarray(X[i])), 'real'), (den(g[k]), 'gen')]):
            for l in range(12):
                axx = ax[l, 2 * k + col]
                axx.plot(tt, sig[l], lw=0.6, color='k' if tag == 'real' else 'tab:red')
                axx.set_yticks([]); axx.set_ylabel(LEADS[l], rotation=0, fontsize=7) if col == 0 else None
            ax[0, 2 * k + col].set_title(tag + '\n' + textwrap.fill(meta.text[i], 30), fontsize=7)
    fig.suptitle(f'{a.run} step {step} | sampler steps {a.steps} w {a.w}')
    fig.tight_layout()
    out = f'{RUNS}/{a.run}/viz_{a.ckpt}_s{a.steps}_w{a.w}.png'
    fig.savefig(out, dpi=110); print('saved', out)


if __name__ == '__main__':
    main()
