"""Train conditional FM / DDPM on PTB-XL.
python train_gen.py --method fm --cond pubmedbert --steps 100000 --name fm_pubmedbert
--cond: onehot (71 SCP codes) or an embedding name in emb/."""
import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from config import EMB, PROC, RUNS, TRAIN_FOLDS
from generative import METHODS
from models import DiT1D


def load_cond(kind):
    meta = pd.read_csv(f'{PROC}/meta.csv')
    if kind == 'onehot':
        C = np.load(f'{PROC}/Y71.npy')
    else:
        E = np.load(f'{EMB}/{kind}.npy')
        E = (E - E.mean(0)) / (E.std(0) + 1e-6)
        C = E[meta.text_idx.values]
    return meta, C.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', default='fm', choices=list(METHODS))
    ap.add_argument('--cond', default='onehot')
    ap.add_argument('--name', default=None)
    ap.add_argument('--steps', type=int, default=100000)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--p_drop', type=float, default=0.1)
    ap.add_argument('--hidden', type=int, default=384)
    ap.add_argument('--depth', type=int, default=12)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    a.name = a.name or f'{a.method}_{a.cond}'
    out = f'{RUNS}/{a.name}'
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed)

    meta, C = load_cond(a.cond)
    X = np.load(f'{PROC}/X.npy', mmap_mode='r')
    idx = np.where(meta.fold.isin(TRAIN_FOLDS))[0]
    X = torch.from_numpy(np.ascontiguousarray(X[idx])).cuda()
    C = torch.from_numpy(C[idx]).cuda()

    net = DiT1D(C.shape[1], hidden=a.hidden, depth=a.depth, heads=a.hidden // 64).cuda()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
    gen = METHODS[a.method]()
    step = 0
    ck = f'{out}/last.pt'
    if os.path.exists(ck):
        s = torch.load(ck, map_location='cuda')
        net.load_state_dict(s['net']); ema.load_state_dict(s['ema']); opt.load_state_dict(s['opt'])
        step = s['step']
        print('resumed from', step)
    json.dump({**vars(a), 'cond_dim': C.shape[1],
               'params_M': sum(p.numel() for p in net.parameters()) / 1e6},
              open(f'{out}/args.json', 'w'), indent=1)
    print(f'{a.name}: {len(idx)} train, params {sum(p.numel() for p in net.parameters())/1e6:.1f}M', flush=True)

    log = open(f'{out}/log.txt', 'a')
    t0, run = time.time(), 0.0
    while step < a.steps:
        b = torch.randint(0, len(idx), (a.bs,), device='cuda')
        drop = torch.rand(a.bs, device='cuda') < a.p_drop
        lr = a.lr * min(1.0, (step + 1) / 2000)
        for g in opt.param_groups:
            g['lr'] = lr
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = gen.loss(net, X[b], C[b], drop)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(0.9999, (1 + step) / (10 + step))
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - d)
        step += 1
        run = 0.99 * run + 0.01 * loss.item() if step > 1 else loss.item()
        if step % 500 == 0:
            msg = f'step {step} loss {run:.4f} lr {lr:.1e} {(time.time()-t0)/500:.3f}s/it'
            print(msg, flush=True); log.write(msg + '\n'); log.flush(); t0 = time.time()
        if step % 10000 == 0 or step == a.steps:
            torch.save({'net': net.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(),
                        'step': step}, ck)
    torch.save({'ema': ema.state_dict(), 'args': vars(a), 'cond_dim': C.shape[1]}, f'{out}/ema.pt')
    print('done', out)


if __name__ == '__main__':
    main()
