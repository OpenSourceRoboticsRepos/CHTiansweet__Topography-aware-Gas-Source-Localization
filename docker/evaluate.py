"""Inference (GSLInference.ipynb) + the paper's Fig. 5 metrics (OSRR replication).

For each held-out sample (trial, encounter k) the U-Net output is cropped to the map size and
  * centroid distance: distance (m) from the probability-weighted centroid of all map cells to the
    ground-truth source (gassource_baselink_to_map), as in the paper's Fig. 5 (top);
  * positive ratio: fraction of map cells with p > 0.5 (Fig. 5, bottom);
  * the same ratio over the whole padded 279x279 output, the centroid of only the p > 0.5 cells
    (the paper does not say which area/weighting it used);
  * argmax distance and a baseline: centroid of a uniform belief over the known map cells.
Inputs follow the training dataset (pad -1, cumulative wind channel, encounter channel).
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import gsl_common as G

PAPER = {1: (1.50, 0.195), 2: (1.28, 0.158), 3: (1.08, 0.123), 4: (0.98, 0.108)}  # read off Fig. 5

ap = argparse.ArgumentParser()
ap.add_argument("weights", nargs="+")
ap.add_argument("--set", default="test", choices=["test", "val"])
ap.add_argument("--cache", default="/tmp/gsl_cache")
a = ap.parse_args()

if a.set == "test":
    samples = G.load_trials(G.TEST_TRIALS, os.path.join(a.cache, "test.npz"))
else:
    tr = G.load_trials(G.TRAIN_TRIALS, os.path.join(a.cache, "train.npz"))
    _, _, vt = G.split_groups([int(s["trial"].split("epoch")[1]) for s in tr])
    samples = [s for s in tr if int(s["trial"].split("epoch")[1]) in vt]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[eval] set={a.set}: {len(samples)} samples from {len(set(s['trial'] for s in samples))} trials; device {dev}")


def metrics(P, s):
    h, w, res = s["h"], s["w"], s["res"]
    p = P[:h, :w]
    ox, oy = s["origin"]
    gx, gy = s["gas"]
    rows, cols = np.indices(p.shape)
    X, Y = ox + cols * res, oy + rows * res
    cx, cy = (p * X).sum() / p.sum(), (p * Y).sum() / p.sum()
    r, c = np.unravel_index(np.argmax(p), p.shape)
    known = s["x"][0][:h, :w] != -1
    ux, uy = X[known].mean(), Y[known].mean()
    q = p * (p > 0.5)
    cdt = np.hypot((q * X).sum() / q.sum() - gx, (q * Y).sum() / q.sum() - gy) if q.sum() > 0 else np.nan
    return dict(cd=np.hypot(cx - gx, cy - gy), pr=(p > 0.5).mean(), pr279=(P > 0.5).mean(), cdt=cdt, am=np.hypot(X[r, c] - gx, Y[r, c] - gy),
                ub=np.hypot(ux - gx, uy - gy), k=s["k"], wc="windchange" in s["trial"])


summary = {}
for wpath in a.weights:
    sd = torch.load(wpath, map_location=dev, weights_only=True)
    sd = sd.get("model", sd)
    nch = sd["inc.double_conv.0.weight"].shape[1]
    model = G.UNet(nch, 1).to(dev).eval()
    model.load_state_dict(sd)
    rows = []
    with torch.no_grad():
        for s in samples:
            x = torch.from_numpy(s["x"] if nch == 3 else s["x2"]).unsqueeze(0).to(dev)
            p = model(x).squeeze().cpu().numpy()
            assert np.isfinite(p).all()
            rows.append(metrics(p, s))
    print(f"\n[eval] {os.path.basename(wpath)} ({nch}-channel input)")
    print(" k   n | centroid dist m (paper) | pos.ratio map (paper) | pos.ratio 279 | centroid p>.5 m | argmax m | uniform m")
    for k in sorted(set(r["k"] for r in rows)):
        rk = [r for r in rows if r["k"] == k]
        cd = np.array([r["cd"] for r in rk]); pr = np.array([r["pr"] for r in rk])
        am = np.array([r["am"] for r in rk]); ub = np.array([r["ub"] for r in rk])
        p279 = np.mean([r["pr279"] for r in rk]); cdt = np.nanmean([r["cdt"] for r in rk])
        pp = PAPER.get(k)
        ps = f"({pp[0]:.2f})" if pp else "(  - )"
        qs = f"({pp[1]:.3f})" if pp else "(  -  )"
        print(f"{k:2d} {len(rk):3d} | {cd.mean():5.2f} +- {cd.std():4.2f} {ps} | {pr.mean():.3f} +- {pr.std():.3f} {qs}"
              f" | {p279:.3f} | {cdt:5.2f} | {am.mean():5.2f} | {ub.mean():5.2f}")
    cd_all = np.mean([r["cd"] for r in rows]); ub_all = np.mean([r["ub"] for r in rows])
    by = {wc: np.mean([r["cd"] for r in rows if r["wc"] == wc]) for wc in (False, True) if any(r["wc"] == wc for r in rows)}
    print(f"all {len(rows)}: centroid {cd_all:.2f} m vs uniform prior {ub_all:.2f} m; "
          + ", ".join(f"{'changing' if k else 'stable'} wind {v:.2f} m" for k, v in by.items()))
    k1 = np.mean([r["cd"] for r in rows if r["k"] == 1]); kl = np.mean([r["cd"] for r in rows if r["k"] >= 3])
    summary[os.path.basename(wpath)] = (cd_all, ub_all, k1, kl)

print()
ok = True
for n, (cd, ub, k1, kl) in summary.items():
    good = cd < ub
    ok &= good
    print(f"[eval] {n}: mean centroid dist {cd:.2f} m (uniform prior {ub:.2f} m), k=1 {k1:.2f} -> k>=3 {kl:.2f} m "
          f"{'OK' if good else 'WORSE THAN PRIOR'}")
print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
