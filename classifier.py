"""1D ResNet ECG classifier trained on real training folds.
Used to evaluate generated ECGs: diagnostic consistency and pooled features for FRD.
python classifier.py --label super --name clf_super_real"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score

from config import PROC, RUNS, TEST_FOLD, TRAIN_FOLDS, VAL_FOLD


class Res(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(i, o, 7, s, 3, bias=False), nn.BatchNorm1d(o), nn.ReLU(),
                               nn.Conv1d(o, o, 7, 1, 3, bias=False), nn.BatchNorm1d(o))
        self.sk = nn.Identity() if i == o and s == 1 else nn.Sequential(
            nn.Conv1d(i, o, 1, s, bias=False), nn.BatchNorm1d(o))

    def forward(self, x):
        return torch.relu(self.f(x) + self.sk(x))


class ResNet1D(nn.Module):
    def __init__(self, n_out, w=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(12, w, 15, 2, 7, bias=False), nn.BatchNorm1d(w), nn.ReLU())
        ch = [w, w, 2 * w, 2 * w, 4 * w, 4 * w]
        self.body = nn.Sequential(*[Res(ch[max(i - 1, 0)], c, 2 if i % 2 == 0 and i else 1)
                                    for i, c in enumerate(ch)])
        self.head = nn.Linear(2 * ch[-1], n_out)

    def features(self, x):
        h = self.body(self.stem(x))
        return torch.cat([h.mean(-1), h.amax(-1)], 1)

    def forward(self, x):
        return self.head(self.features(x))


def evaluate(net, X, Y, bs=1024):
    net.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            P.append(torch.sigmoid(net(torch.from_numpy(X[i:i + bs]).cuda())).cpu())
    P = torch.cat(P).numpy()
    ok = Y.sum(0) > 0
    auc = roc_auc_score(Y[:, ok], P[:, ok], average=None)
    f1 = f1_score(Y[:, ok], P[:, ok] > 0.5, average=None, zero_division=0)
    return float(auc.mean()), float(f1.mean()), auc.tolist(), f1.tolist(), P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', default='super', choices=['super', '71'])
    ap.add_argument('--name', default=None)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    a.name = a.name or f'clf_{a.label}_real'
    out = f'{RUNS}/{a.name}'; os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    meta = pd.read_csv(f'{PROC}/meta.csv')
    X = np.load(f'{PROC}/X.npy', mmap_mode='r')
    Y = np.load(f'{PROC}/Ysuper.npy' if a.label == 'super' else f'{PROC}/Y71.npy')
    sel = lambda f: np.where(meta.fold.isin(f))[0]
    tr, va, te = sel(TRAIN_FOLDS), sel([VAL_FOLD]), sel([TEST_FOLD])
    Xtr, Ytr = np.asarray(X[tr]), Y[tr]
    Xva, Xte = np.asarray(X[va]), np.asarray(X[te])

    net = ResNet1D(Y.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    n_it = a.epochs * (len(Xtr) // 128)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=n_it)
    Xg, Yg = torch.from_numpy(Xtr).cuda(), torch.from_numpy(Ytr.astype(np.float32)).cuda()
    best, it = -1, 0
    for ep in range(a.epochs):
        net.train()
        for b in torch.randperm(len(Xg), device='cuda')[:len(Xg) // 128 * 128].view(-1, 128):
            loss = nn.functional.binary_cross_entropy_with_logits(net(Xg[b]), Yg[b])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); it += 1
        auc = evaluate(net, Xva, Y[va])[0]
        print(f'ep {ep} loss {loss.item():.4f} val_auc {auc:.4f}', flush=True)
        if auc > best:
            best = auc; torch.save(net.state_dict(), f'{out}/best.pt')
    net.load_state_dict(torch.load(f'{out}/best.pt'))
    auc, f1, aucs, f1s, _ = evaluate(net, Xte, Y[te])
    res = {'val_auc': best, 'test_auc': auc, 'test_f1': f1, 'per_class_auc': aucs, 'per_class_f1': f1s,
           'n_train': len(Xtr), 'args': vars(a)}
    json.dump(res, open(f'{out}/result.json', 'w'), indent=1)
    print('TEST auc', auc, 'f1', f1)


if __name__ == '__main__':
    main()
