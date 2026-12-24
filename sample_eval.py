"""One independent seed per configuration, shared ECGs for AUROC, F1 and FRD."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from classifier import ResNet1D
from config import PROC, RUNS, TEST_FOLD
from frd import pooled, read_samples, score
from generative import METHODS
from models import DiT1D
from train_gen import load_cond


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


def evaluate_run(run, steps, weights, *, sampler=None, clf_name='clf_super_real',
                 reuse=False, save=False, ablation=False):
    directory = Path(RUNS) / run
    meta = pd.read_csv(f'{PROC}/meta.csv')
    te = np.flatnonzero(meta.fold == TEST_FOLD)
    real = np.load(f'{PROC}/X.npy', mmap_mode='r')[te]
    labels = np.load(f'{PROC}/Ysuper.npy')[te]
    clf = ResNet1D(labels.shape[1]).cuda().eval()
    clf.load_state_dict(torch.load(f'{RUNS}/{clf_name}/best.pt', map_location='cuda'))
    reference = pooled(clf, real)
    net = None
    for w in weights:
        for st in steps:
            name = f's{st}_w{float(w)}'
            key = f'{sampler or "default"}_{name}'
            path = directory / 'gen' / (f'{key if sampler else name}.npz')
            elapsed = None
            if reuse:
                signals = read_samples(path, te)
            else:
                if net is None:
                    net, args = load_gen(run)
                    _, cond = load_cond(args['cond'])
                    if sampler and args['method'] != 'fm':
                        raise ValueError('--sampler is for FM only. DDPM uses DDIM by default.')
                torch.manual_seed(0)
                torch.cuda.synchronize()
                start = time.perf_counter()
                signals = generate(net, args['method'], cond[te], st, w, sampler)
                torch.cuda.synchronize()
                elapsed = 1000 * (time.perf_counter() - start) / len(te)
                # Match the archived float16 NPZs, even if --save is omitted.
                if st in (50, 200):
                    signals = signals.astype(np.float16)
                if save:
                    path.parent.mkdir(exist_ok=True)
                    np.savez_compressed(path, X=signals, idx=te)
                signals = signals.astype(np.float32, copy=False)
            result = dict(steps=st, w=w, sampler=sampler, seed=0,
                          source='npz' if reuse else 'generated',
                          **score(clf, signals, labels, reference, ablation))
            if elapsed is not None:
                result['ms_per_sample'] = elapsed
            yield key, result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', required=True)
    ap.add_argument('--steps', type=int, nargs='+', default=[50])
    ap.add_argument('--w', type=float, nargs='+', default=[1.0])
    ap.add_argument('--sampler', choices=['euler', 'heun'], help='FM override, default Euler')
    ap.add_argument('--clf', default='clf_super_real')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--save', action='store_true', help='save generated ECGs in gen/')
    mode.add_argument('--reuse', action='store_true', help='read existing gen/ NPZs instead of sampling')
    ap.add_argument('--ablation', action='store_true', help='also compute max and concatenated distances')
    a = ap.parse_args()
    if min(a.steps) < 1:
        ap.error('steps must be positive')
    path = Path(RUNS) / a.run / 'eval.json'
    results = json.loads(path.read_text()) if path.exists() else {}
    if any('fid' in row for row in results.values()):
        archive = path.with_name('eval_legacy.json')
        if not archive.exists():
            archive.write_bytes(path.read_bytes())
        results = {k: v for k, v in results.items() if 'frd' in v}
    for key, row in evaluate_run(a.run, a.steps, a.w, sampler=a.sampler, clf_name=a.clf,
                                 reuse=a.reuse, save=a.save, ablation=a.ablation):
        if a.reuse and key in results and 'ms_per_sample' in results[key]:
            row['ms_per_sample'] = results[key]['ms_per_sample']
        results[key] = row
        print(key, row, flush=True)
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(results, indent=1, allow_nan=False) + '\n')
        tmp.replace(path)


if __name__ == '__main__':
    main()
