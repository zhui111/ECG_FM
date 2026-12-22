"""Encode unique diagnosis texts with frozen PubMedBERT -> emb/pubmedbert.npy (n_text, 768)."""
import argparse
import json
import os

import numpy as np
import torch

from config import EMB, PRETRAINED, PROC

ENCODERS = {
    'pubmedbert': f'{PRETRAINED}/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext',
}


@torch.no_grad()
def encode(name, texts, bs=64):
    from transformers import AutoModel, AutoTokenizer
    path = ENCODERS[name]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path).cuda().eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                return_tensors='pt').to('cuda')
        o = model(**b, output_hidden_states=True)
        m = b.attention_mask.unsqueeze(-1).float()
        h = o.hidden_states[-1]
        out.append(((h.float() * m).sum(1) / m.sum(1)).cpu())
        print(f'{name} {i + len(b.input_ids)}/{len(texts)}', flush=True)
    return torch.cat(out).numpy()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--enc', nargs='+', default=['pubmedbert'], choices=list(ENCODERS))
    a = ap.parse_args()
    os.makedirs(EMB, exist_ok=True)
    texts = json.load(open(f'{PROC}/texts.json'))
    for n in a.enc:
        e = encode(n, texts)
        np.save(f'{EMB}/{n}.npy', e.astype(np.float32))
        print('saved', n, e.shape, flush=True)
