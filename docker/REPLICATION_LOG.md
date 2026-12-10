---
venue: ICRA
year: 2025
repo: CHTiansweet__Topography-aware-Gas-Source-Localization
url: https://github.com/CHTiansweet/Topography-aware-Gas-Source-Localization
commit: ca0c387
paper: "Deep Learning Based Topography Aware Gas Source Localization with Mobile Robot"
languages: Jupyter Notebook (Python, PyTorch)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/gsl_common.py, docker/train.py, docker/evaluate.py, docker/run_demo.sh
base_image: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
gpu_required: optional
data: "bundled: 64 stable-wind + 8 changing-wind trials (occupancy maps, wind, poses, labels, source pose); 4 pretrained U-Nets in model/"
demo: "evaluates the released U-Nets on the 12 held-out trials (47 encounter samples) with the paper's Fig. 5 metrics per encounter number; train.py retrains with the notebook schedule"
run_command: "docker build -t osrr/chtiansweet__topography-aware-gas-source-localization:demo . && docker run --rm --gpus all osrr/chtiansweet__topography-aware-gas-source-localization:demo"
result: partial
result_detail: "full retrain (100 epochs, batch 8, 58 min on RTX 3080 Laptop) reproduces the released unet_model_final_1 (test centroid distance 2.13 vs 2.10 m, argmax distance 1.04->0.63 m vs 1.31->1.09 m over encounters 1-4; uniform prior 2.92 m), but the paper's Fig. 5 values (centroid 1.50->0.98 m, positive ratio 0.195->0.108) are not matched under its stated metric definitions (2.25->2.08 m, ratio 0.01)"
fixes: "Colab/Drive paths replaced by local data/; notebook code moved into scripts (pixel loops vectorised, same output); per-epoch checkpoint/resume added; metrics of Fig. 5 implemented (not in the repo)"
image_size: 7.05 GB
build_minutes: 9
work_minutes: 80
date: "2026-12-10"
---

## Summary

The earlier run (2026-12-07) skipped this repo as `skipped_nn` (U-Net training); this rerun on the training
machine does the training.

The paper trains a U-Net that maps a 3-channel 279x279 tensor recorded at each plume encounter (occupancy map,
cumulative wind half-plane map, encounter mask) to a per-cell probability of the gas-source location. The code is
four Google Colab notebooks. I moved the dataset, model, loss and training loop out of the notebooks into
scripts without changing the logic, added the evaluation metrics described in the paper (they are not in the
repo) and containerised everything. Then:

- I evaluated the four released models in `model/`;
- I retrained the model with the notebook's schedule (100 epochs, batch 8, Adam lr 1e-5, ReduceLROnPlateau),
  on 239 encounters from 60 trials (956 samples with the rotation augmentation; the notebook printed 956 too).

The retrained model behaves almost exactly like the released `unet_model_final_1.pth`, the 3-channel model the
notebook saves (`unet_model_3d_final_1.pth`). Both beat a uniform prior and improve as encounters accumulate.
The absolute numbers of the paper's Fig. 5 are not reproduced under the metric definitions given in the text, so
the result is `partial`.

## Repository

HEAD ca0c387 (2025-05-30), the same as upstream. `data/normalcondition/epoch1..64` (1..60 train the model),
`data/windchange/epoch61..64,70..77` (61..64 are byte-identical copies of the normalcondition trials; 70..77 have
changing wind), `train/` (labeler, GSL_train, GSLInference, resultvis notebooks, Colab and Drive paths),
`model/` (4 state dicts in Git LFS, 124 MB each: `unet_model_final.pth` takes a 2-channel input
(map_proceeded + wind, the commented-out variant in the notebook); `_1/_2/_3` take 3 channels). The
"Robotcontrol" part mentioned in the README is not in the repo.

## Steps

1. I read the notebooks and the preprint (github.com/CHTiansweet/CHTian/blob/master/files/GSL_preprint.pdf).
   Training settings in the paper: 4:1 group split by trial, batch 8, lr 1e-5, LR halving, weight decay 0.01
   (the notebook uses 0.1; I kept the notebook value), 100 epochs. Evaluation (Sec. V, Fig. 5):
   - the "distance from the probability distribution centroid to the actual gas source";
   - the "ratio of positive grids" (cells with p > 0.5);
   - both per encounter number 1-4, on the testing trials.

   The paper has 8 stable-wind and 8 changing-wind test trials; only 4 + 8 are released. I read the Fig. 5
   values off the plot: distance 1.50 / 1.28 / 1.08 / 0.98 m and ratio 0.195 / 0.158 / 0.123 / 0.108.
2. `docker/gsl_common.py` holds the notebook code with the Drive paths replaced. I vectorised the per-pixel
   Python loops (encounter mask, wind half-plane marking); the output is identical. Samples are cached to `.npz`.
   `docker/train.py` is the notebook training loop with a checkpoint every epoch. `docker/evaluate.py` runs the
   GSLInference preprocessing (the training-style input) and computes the Fig. 5 metrics on the cropped map.
   It also reports:
   - the positive ratio over the full padded 279x279 output;
   - the centroid of only the p > 0.5 cells;
   - the argmax distance;
   - a baseline: the centroid of a uniform belief over the known map cells.
3. I built the Dockerfile on pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime (pull ~8 min, build 35 s, 7.05 GB).
   The first attempt waited forever on a `pgrep` loop that matched itself (my mistake, not the repo's).
4. Demo on the released models: GPU, 8 s, `[demo] RESULT: PASS`.
5. I tried preprocessing and metric variants on the released models. The notebook pads the map channel with 0
   at inference instead of -1; this makes no difference (< 0.01 m). I also tried masking the centroid to
   known/free cells; this makes it worse (~2.4 m).
6. Retraining at the full schedule with batch 8 (fits easily in 16 GB). It ran in the background with
   `--shm-size=2g`, about 35 s per epoch, 3489 s in total. The split was the same as the notebook's
   (GroupShuffleSplit, seed 42; validation trials 1, 6, 13, 14, 34, 37, 46, 47, 49, 51, 55, 58).

## Result

Training loss curve (notebook output in parentheses: train 0.2324, val 0.2626 at epoch 100):
```
Epoch [1/100], Train Loss: 0.8594, Val Loss: 0.8150, lr 1.00e-05, 28s
Epoch [50/100], Train Loss: 0.3157, Val Loss: 0.3322, lr 1.00e-05, 35s
Epoch [100/100], Train Loss: 0.2759, Val Loss: 0.3029, lr 7.81e-08, 35s
[train] done: final train 0.2759 val 0.3029; total 3489s -> /out/retrain/unet_final.pth
```

Held-out test trials (12 trials, 47 samples), per encounter number k. Columns:
- C: centroid distance in m (paper value in parentheses);
- R: positive ratio over the map;
- R279: positive ratio over the padded 279x279 output;
- Ct: centroid of the p > 0.5 cells, in m;
- A: argmax distance in m.

The uniform-prior baseline is 3.04 / 2.95 / 2.86 / 2.82 m.

| model | k=1 C / R / R279 / Ct / A | k=4 C / R / R279 / Ct / A | mean C |
|---|---|---|---|
| paper Fig. 5 | 1.50 / 0.195 | 0.98 / 0.108 | - |
| retrained (this run) | 2.25 / 0.007 / 0.003 / 0.53 / 1.04 | 2.08 / 0.013 / 0.006 / 0.64 / 0.63 | 2.13 |
| released final_1 | 2.22 / 0.005 / 0.002 / 1.01 / 1.31 | 2.05 / 0.005 / 0.002 / 0.54 / 1.09 | 2.10 |
| released final_2 | 2.51 / 0.515 / 0.189 / 2.53 / 2.47 | 2.16 / 0.393 / 0.162 / 1.96 / 0.89 | 2.32 |
| released final_3 | 2.48 / 0.469 / 0.172 / 2.51 / 2.27 | 2.12 / 0.367 / 0.152 / 1.84 / 1.00 | 2.29 |
| released final (2-ch) | 2.53 / 0.646 / 0.237 / 2.65 / 2.44 | 2.18 / 0.545 / 0.224 / 2.23 / 1.34 | 2.34 |

On the validation split, the retrained model gets a mean centroid distance of 2.19 m (uniform prior 3.14 m) and
an argmax distance of 1.36 -> 0.39 m from k=1 to k=4; released final_1 gets 2.07 m. Stable and changing wind
give the same accuracy (2.09 vs 2.15 m), which agrees with the paper's robustness claim (Sec. V-B).

What reproduces: the training runs at the paper's schedule; the retrained network matches the released one; the
predictions are much better than the prior and get sharper and closer as encounters accumulate.

What does not reproduce: the absolute Fig. 5 values. With the centroid over all map cells, the distance is about
2.1 m instead of 1.0-1.5 m. The released model whose positive ratio is in the paper's range is final_2/_3, and
only when counted over the padded 279x279 output (0.19 -> 0.16). Their centroid distance (2.2-2.5 m) is still far
from the paper's. The paper does not say which checkpoint, normalisation or area it used for Fig. 5, and its
test set is partly unreleased (12 of 16 trials).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/CHTiansweet__Topography-aware-Gas-Source-Localization.git
cd CHTiansweet__Topography-aware-Gas-Source-Localization
git lfs pull   # model/*.pth
docker build --progress=plain -t osrr/chtiansweet__topography-aware-gas-source-localization:demo .
# released models on the held-out trials
docker run --rm --gpus all osrr/chtiansweet__topography-aware-gas-source-localization:demo
# retrain (about 1 h on an RTX 3080 Laptop; resumable from <out>/retrain/checkpoint.pth)
docker run --rm --gpus all --shm-size=2g -v <out>:/out osrr/chtiansweet__topography-aware-gas-source-localization:demo \
  python3 docker/train.py --out /out/retrain --epochs 100
docker run --rm --gpus all -v <out>:/out osrr/chtiansweet__topography-aware-gas-source-localization:demo \
  python3 docker/evaluate.py /out/retrain/unet_final.pth [--set val]
```
Without `--gpus all` everything runs on CPU: the evaluation takes a few minutes; training is impractical.

## Limitations / notes

- The repo has no evaluation-metric code. The Fig. 5 metrics are my reading of the paper's text, and the
  paper's values are read off a plot.
- Weight decay is 0.1 as in the notebook; the paper text says 0.01. I ran one seed only.
- The last GSLInference cell, as committed, runs a "no wind" ablation: it zeroes the wind channel when every
  cell is set and writes `result_nowind*.txt`. I did not reproduce that ablation. The demo uses the
  training-style input with wind.
- The online robot loop (Cartographer SLAM, event-based plume detection, human-in-the-loop, Jetson Nano) and the
  "Robotcontrol" code are not released. Only the offline prediction on recorded trials is replicated.
- Scratch on the GE66 laptop: logs and checkpoints in `~/osrr_scratch/CHTiansweet__Topography-aware-Gas-Source-Localization`.
