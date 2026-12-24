import os, sys, json, time, types, argparse
from pathlib import Path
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
from classifier import ResNet1D
from frd import pooled, read_samples, score
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=f"{ROOT}/sssd_ckpt/sssd_ecg_100000_model.pkl")
ap.add_argument("--bs", type=int, default=400)
ap.add_argument("--n", type=int, default=0, help="0 = full test set")
ap.add_argument("--dry", action="store_true", help="random weights, skip ckpt")
ap.add_argument("--reuse", action="store_true", help="read the existing samples.npz")
ap.add_argument("--ablation", action="store_true", help="also compute max and concatenated distances")
args = ap.parse_args()
if args.reuse and (args.dry or args.n):
    ap.error("--reuse requires the complete saved test set")
if args.n < 0 or args.n == 1 or args.bs < 1:
    ap.error("use --n 0 for the full dataset, or at least two samples, and a positive batch size")

import yaml
with open(f"{SSSD}/config/config_SSSD_ECG.json") as f:
    cfg = yaml.safe_load(f)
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

od = f"{RUNS}/sssd_ecg" + ("_dry" if args.dry else "")
if args.n:
    od += f"_n{args.n}"
os.makedirs(od, exist_ok=True)
ms = None
if args.reuse:
    G = read_samples(f"{od}/samples.npz", te, key="G")
else:
    torch.manual_seed(0); np.random.seed(0)
    net = SSSD_ECG(**cfg["wavenet_config"]).cuda().eval()
    if not args.dry:
        net.load_state_dict(torch.load(args.ckpt, map_location="cuda")["model_state_dict"])
    dh = calc_diffusion_hyperparams(**cfg["diffusion_config"])
    dh = {k: v.cuda() if torch.is_tensor(v) else v for k, v in dh.items()}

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

    np.savez_compressed(f"{od}/samples.npz", G=G, idx=te)

clf = ResNet1D(5).cuda().eval()
clf.load_state_dict(torch.load(f"{RUNS}/clf_super_real/best.pt", map_location="cuda"))
res = score(clf, G, Ys, pooled(clf, Xr), args.ablation)
for key, target in (("consist_auc", "auroc"), ("consist_f1", "f1"), ("per_class_auc", "aucs")):
    res[target] = res.pop(key)
res.update(steps=cfg["diffusion_config"]["T"], w=1.0, seed=0,
           source="npz" if args.reuse else "generated")
if ms is not None:
    res["ms_per_sample"] = ms
path = Path(od) / "eval.json"
if path.exists():
    previous = json.loads(path.read_text())
    archive = path.with_name("eval_legacy.json")
    if "fid" in previous and not archive.exists():
        archive.write_bytes(path.read_bytes())
    if args.reuse and "ms_per_sample" in previous:
        res["ms_per_sample"] = previous["ms_per_sample"]
print(json.dumps(res, indent=1))
path.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
