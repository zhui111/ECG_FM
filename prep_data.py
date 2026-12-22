"""PTB-XL 100Hz -> X.npy (N,12,1000, per-lead standardized), meta.csv, labels, texts."""
import ast
import json
import os

import numpy as np
import pandas as pd

from config import PROC, RAW, SUPER, TRAIN_FOLDS

os.makedirs(PROC, exist_ok=True)
db = pd.read_csv(f'{RAW}/ptbxl_database.csv', index_col='ecg_id')
scp = pd.read_csv(f'{RAW}/scp_statements.csv', index_col=0)
db['scp_codes'] = db.scp_codes.apply(ast.literal_eval)


def load(fn):
    a = np.fromfile(f'{RAW}/{fn}.dat', dtype='<i2').reshape(1000, 12)
    return (a.T / 1000.0).astype(np.float32)


X = np.stack([load(f) for f in db.filename_lr])
train = db.strat_fold.isin(TRAIN_FOLDS).values
mean = X[train].mean(axis=(0, 2), keepdims=True)
std = X[train].std(axis=(0, 2), keepdims=True)
np.save(f'{PROC}/X.npy', ((X - mean) / std).astype(np.float32))
np.savez(f'{PROC}/stats.npz', mean=mean[0], std=std[0])

codes = sorted(scp.index)
Y = np.zeros((len(db), len(codes)), np.float32)
Ys = np.zeros((len(db), len(SUPER)), np.float32)
order = {'rhythm': 0, 'diagnostic': 1, 'form': 2}


def kind(c):
    r = scp.loc[c]
    return 'rhythm' if r.rhythm == 1 else 'diagnostic' if r.diagnostic == 1 else 'form'


texts = []
for i, d in enumerate(db.scp_codes):
    for c in d:
        Y[i, codes.index(c)] = 1
        sc = scp.loc[c].diagnostic_class
        if isinstance(sc, str) and sc in SUPER:
            Ys[i, SUPER.index(sc)] = 1
    cs = sorted(d, key=lambda c: (order[kind(c)], -d[c]))
    texts.append('; '.join(scp.loc[c].description for c in cs) + '.')

uniq = sorted(set(texts))
meta = pd.DataFrame({'ecg_id': db.index, 'fold': db.strat_fold.values, 'text': texts,
                     'text_idx': [uniq.index(t) for t in texts],
                     'age': db.age.values, 'sex': db.sex.values})
meta.to_csv(f'{PROC}/meta.csv', index=False)
np.save(f'{PROC}/Y71.npy', Y)
np.save(f'{PROC}/Ysuper.npy', Ys)
json.dump(codes, open(f'{PROC}/codes.json', 'w'))
json.dump(uniq, open(f'{PROC}/texts.json', 'w'), indent=0)
print('X', X.shape, 'unique texts', len(uniq), 'super counts', Ys.sum(0))
print(meta.text.head(5).tolist())
