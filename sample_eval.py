"""Generate ECGs for test-fold conditions and evaluate against the real test set.
python sample_eval.py --run fm_pubmedbert --steps 1 2 4 8 16 50 --w 1.0 2.0
Metrics: diagnostic consistency (super-class AUROC of eval clf on generated), FID on clf features, time."""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy import linalg

from classifier import ResNet1D, evaluate
from config import PROC, RUNS, TEST_FOLD
from generative import METHODS
from models import DiT1D
from train_gen import load_cond


def fid(a, b):
    m1, m2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs = linalg.sqrtm(s1 @ s2).real
    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs))


@torch.no_grad()
def feats(clf, X, bs=1024):
    return torch.cat([clf.features(torch.from_numpy(X[i:i + bs]).cuda()).cpu()
                      for i in range(0, len(X), bs)]).numpy()


def load_gen(run):
    s = torch.load(f'{RUNS}/{run}/ema.pt', map_location='cuda')
    a = s['args']
    net = DiT1D(s['cond_dim'], hidden=a['hidden'], depth=a['depth'], heads=a['hidden'] // 64).cuda()
    net.load_state_dict(s['ema']); net.eval()
    return net, a


def generate(net, method, C, steps, w, sampler=None, bs=1000):
    gen = METHODS[method](); out = []
    kw = {'method': sampler} if sampler else {}
    for i in range(0, len(C), bs):
        c = torch.from_numpy(C[i:i + bs]).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out.append(gen.sample(net, c, (len(c), 12, 1000), steps=steps, w=w, **kw).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--steps', type=int, nargs='+', default=[50])
    ap.add_argument('--w', type=float, nargs='+', default=[1.0])
    ap.add_argument('--sampler', default=None, help='fm: euler|heun')
    ap.add_argument('--clf', default='clf_super_real')
    ap.add_argument('--save', action='store_true', help='save generated npz')
    a = ap.parse_args()
    torch.manual_seed(0)
    net, ga = load_gen(a.run)
    meta, C = load_cond(ga['cond'])
    te = np.where(meta.fold == TEST_FOLD)[0]
    Xreal = np.load(f'{PROC}/X.npy', mmap_mode='r')[te]
    Ys = np.load(f'{PROC}/Ysuper.npy')[te]
    clf = ResNet1D(Ys.shape[1]).cuda()
    clf.load_state_dict(torch.load(f'{RUNS}/{a.clf}/best.pt')); clf.eval()
    f_real = feats(clf, np.asarray(Xreal))
    real_auc = evaluate(clf, np.asarray(Xreal), Ys)[0]

    res_path = f'{RUNS}/{a.run}/eval.json'
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for w in a.w:
        for st in a.steps:
            torch.cuda.synchronize(); t0 = time.time()
            Xg = generate(net, ga['method'], C[te], st, w, a.sampler).astype(np.float32)
            torch.cuda.synchronize(); dt = time.time() - t0
            auc, f1, aucs, _, _ = evaluate(clf, Xg, Ys)
            r = {'steps': st, 'w': w, 'sampler': a.sampler, 'consist_auc': auc, 'consist_f1': f1,
                 'per_class_auc': aucs, 'fid': fid(feats(clf, Xg), f_real),
                 'ms_per_sample': 1000 * dt / len(te), 'real_auc': real_auc}
            key = f'{a.sampler or "default"}_s{st}_w{w}'
            res[key] = r
            print(key, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
            if a.save:
                np.savez_compressed(f'{RUNS}/{a.run}/gen_{key}.npz', X=Xg.astype(np.float16), idx=te)
            json.dump(res, open(res_path, 'w'), indent=1)


if __name__ == '__main__':
    main()
