"""GSL_train.ipynb training loop as a script (OSRR replication), with per-epoch checkpoint/resume.

Notebook settings kept: trials 1..60, 4x rot90 augmentation, GroupShuffleSplit 4:1 (seed 42),
batch 8, Adam lr 1e-5 weight_decay 0.1 (paper text says 0.01), ReduceLROnPlateau(0.5, patience 5),
CustomLoss(positive_weight=5), 100 epochs.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(__file__))
import gsl_common as G

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/out")
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed)
np.random.seed(a.seed)

t0 = time.time()
samples = G.load_trials(G.TRAIN_TRIALS, os.path.join(a.out, "cache_train.npz"))
groups = [int(s["trial"].split("epoch")[1]) for s in samples]
ds = G.GSLDataset(samples, groups)
tr, va, val_trials = G.split_groups(groups)
print(f"[train] samples {len(ds)} (originals {len(samples)}), train {len(tr)}, val {len(va)}; "
      f"val trials {val_trials}; data prep {time.time()-t0:.0f}s", flush=True)

dl_tr = DataLoader(Subset(ds, tr), batch_size=a.batch, shuffle=True, num_workers=2)
dl_va = DataLoader(Subset(ds, va), batch_size=a.batch, shuffle=False, num_workers=2)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[train] device {dev} {torch.cuda.get_device_name(0) if dev.type=='cuda' else ''}", flush=True)
model = G.UNet(3, 1).to(dev)
crit = G.CustomLoss(positive_weight=5.0)
opt = optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)

ck = os.path.join(a.out, "checkpoint.pth")
start, hist = 0, []
if os.path.exists(ck):
    c = torch.load(ck, map_location=dev, weights_only=False)
    model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
    start, hist = c["epoch"], c["hist"]
    torch.set_rng_state(c["rng"])
    print(f"[train] resumed at epoch {start}", flush=True)

for ep in range(start, a.epochs):
    te = time.time()
    model.train(); tl = 0
    for x, m in dl_tr:
        x, m = x.to(dev), m.to(dev).unsqueeze(1).float()
        loss = crit(model(x), m)
        opt.zero_grad(); loss.backward(); opt.step()
        tl += loss.item()
    tl /= len(dl_tr)
    model.eval(); vl = 0
    with torch.no_grad():
        for x, m in dl_va:
            x, m = x.to(dev), m.to(dev).unsqueeze(1).float()
            vl += crit(model(x), m).item()
    vl /= len(dl_va)
    sched.step(vl)
    hist.append((tl, vl))
    print(f"Epoch [{ep+1}/{a.epochs}], Train Loss: {tl:.4f}, Val Loss: {vl:.4f}, "
          f"lr {opt.param_groups[0]['lr']:.2e}, {time.time()-te:.0f}s", flush=True)
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                    epoch=ep + 1, hist=hist, rng=torch.get_rng_state()), ck + ".tmp")
    os.replace(ck + ".tmp", ck)

torch.save(model.state_dict(), os.path.join(a.out, "unet_final.pth"))
print(f"[train] done: final train {hist[-1][0]:.4f} val {hist[-1][1]:.4f}; "
      f"total {time.time()-t0:.0f}s -> {a.out}/unet_final.pth", flush=True)
