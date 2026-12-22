import os, sys, json, time, types, argparse
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
SSSD = f"{HERE}/sssd/src/sssd"
sys.path = [SSSD] + [p for p in sys.path if os.path.abspath(p or ".") != HERE]
pl = types.ModuleType("pytorch_lightning"); plu = types.ModuleType("pytorch_lightning.utilities")
plu.rank_zero_only = lambda f: f; pl.utilities = plu
sys.modules.update({"pytorch_lightning": pl, "pytorch_lightning.utilities": plu})
from models.SSSD_ECG import SSSD_ECG
from utils.util import calc_diffusion_hyperparams, sampling_label
for k in [k for k in sys.modules if k.split(".")[0] in ("models", "utils")]: del sys.modules[k]
sys.path = [HERE] + [p for p in sys.path if p != SSSD]
from config import PROC, ROOT, RUNS, TEST_FOLD
from classifier import ResNet1D, evaluate
from sample_eval import fid, feats
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=f"{ROOT}/sssd_ckpt/sssd_ecg_100000_model.pkl")
ap.add_argument("--bs", type=int, default=400)
ap.add_argument("--n", type=int, default=0, help="0 = full test set")
ap.add_argument("--dry", action="store_true", help="random weights, skip ckpt")
args = ap.parse_args()

import yaml; cfg = yaml.safe_load(open(f"{SSSD}/config/config_SSSD_ECG.json"))
torch.manual_seed(0); np.random.seed(0)
net = SSSD_ECG(**cfg["wavenet_config"]).cuda().eval()
if not args.dry:
    net.load_state_dict(torch.load(args.ckpt, map_location="cuda")["model_state_dict"])
dh = calc_diffusion_hyperparams(**cfg["diffusion_config"])
dh = {k: v.cuda() if torch.is_tensor(v) else v for k, v in dh.items()}

meta = pd.read_csv(f"{PROC}/meta.csv")
te = np.where(meta.fold.values == TEST_FOLD)[0]
if args.n: te = te[:args.n]
Y71 = np.load(f"{PROC}/Y71.npy")[te].astype(np.float32)
Ys = np.load(f"{PROC}/Ysuper.npy")[te]
st = np.load(f"{PROC}/stats.npz"); mean, std = st["mean"], st["std"]
Xr = np.load(f"{PROC}/X.npy", mmap_mode="r")[te].astype(np.float32)

def four_leads(t):
    I, ch, avf = t[:, 0:1], t[:, 1:7], t[:, 7:8]
    return torch.cat([I, 0.5 * I + avf, ch, -0.5 * I + avf, -0.75 * I - 0.5 * avf, 0.75 * I - 0.5 * avf, avf], 1)
REORDER = [0, 1, 8, 9, 10, 11, 2, 3, 4, 5, 6, 7]

out, t0 = [], time.time()
for i in range(0, len(te), args.bs):
    c = torch.from_numpy(Y71[i:i + args.bs]).cuda()
    x = sampling_label(net, (len(c), 8, 1000), dh, cond=c)
    out.append(four_leads(x)[:, REORDER].float().cpu().numpy())
    print(f"{i + len(c)}/{len(te)} {time.time() - t0:.0f}s", flush=True)
ms = (time.time() - t0) / len(te) * 1000
G_mv = np.concatenate(out)
print("gen std (mV):", G_mv.std((0, 2)).round(3))
print("real std (mV):", (Xr * std + mean).std((0, 2)).round(3))
G = ((G_mv - mean) / std).astype(np.float32)

clf = ResNet1D(5).cuda().eval()
clf.load_state_dict(torch.load(f"{RUNS}/clf_super_real/best.pt"))
auc, f1, aucs, _, _ = evaluate(clf, G, Ys)
fd = fid(feats(clf, G), feats(clf, Xr))
res = {"auroc": float(auc), "f1": float(f1), "fid": float(fd), "ms_per_sample": ms,
       "aucs": [float(a) for a in aucs], "n": len(te), "steps": cfg["diffusion_config"]["T"]}
print(json.dumps(res, indent=1))
od = f"{RUNS}/sssd_ecg" + ("_dry" if args.dry else ""); os.makedirs(od, exist_ok=True)
json.dump(res, open(f"{od}/eval.json", "w"), indent=1)
np.savez_compressed(f"{od}/samples.npz", G=G, idx=te)
