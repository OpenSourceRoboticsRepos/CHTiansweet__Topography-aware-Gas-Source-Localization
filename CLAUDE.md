# CLAUDE.md

## What this is

Code and data for "Deep Learning Based Topography Aware Gas Source Localization with Mobile Robot"
(ICRA 2025). A U-Net takes a 3-channel 279x279 tensor recorded at each plume encounter (occupancy grid
map, cumulative wind half-plane map, plume-encounter mask) and outputs a per-cell probability map of
the gas-source location. Training labels (`labelN.txt`) are cones around the true source whose radius
shrinks with the encounter number (`labeler.ipynb`).

## Layout

- `data/normalcondition/epoch1..64`: trials (an "epoch" = one trial) with stable wind; 1..60 train the model.
- `data/windchange/epoch61..64, 70..77`: test trials (61..64 are identical copies of the normalcondition ones;
  70..77 have changing wind).
  Per encounter n: `map<n>.txt` (occupancy, -1 unknown), `map_proceeded_<n>.txt` (same with encounters marked
  233), `wind_<n>.txt` (`speed,angle`; `0,0` = no reading), `baselink_to_map_<n>.txt` (robot pose),
  `label<n>.txt`; `gassource_baselink_to_map.txt` = ground-truth source.
- `train/*.ipynb`: Google Colab notebooks (labeler, GSL_train, GSLInference, resultvis), Drive paths hard-coded.
- `model/*.pth`: four released state dicts (`unet_model_final.pth` is a 2-channel variant: map_proceeded + wind;
  `_1/_2/_3` are 3-channel).
- `GSLdemo.mp4`, `overallperformance.png`: media. The README's "Robotcontrol" part is not in the repo.

## Build / run (Docker, OSRR replication)

```
docker build --progress=plain -t osrr/chtiansweet__topography-aware-gas-source-localization:demo .
docker run --rm --gpus all osrr/chtiansweet__topography-aware-gas-source-localization:demo     # eval released models
docker run --rm --gpus all --shm-size=2g -v <out>:/out osrr/chtiansweet__topography-aware-gas-source-localization:demo \
  python3 docker/train.py --out /out --epochs 100                                               # retrain (resumable)
docker run --rm --gpus all -v <out>:/out osrr/chtiansweet__topography-aware-gas-source-localization:demo \
  python3 docker/evaluate.py /out/unet_final.pth [--set val]
```

CPU works too (drop `--gpus all`); training on CPU is slow.

## Replication files

- `Dockerfile` (pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime + scipy, scikit-learn, matplotlib), `.dockerignore`.
- `docker/gsl_common.py`: notebook dataset/U-Net/loss code (paths fixed, pixel loops vectorised, sample cache).
- `docker/train.py`: GSL_train.ipynb loop (batch 8, Adam lr 1e-5, wd 0.1, ReduceLROnPlateau, 100 epochs),
  checkpoint every epoch.
- `docker/evaluate.py`: inference on held-out trials + the paper's Fig. 5 metrics (centroid distance, ratio of
  cells with p > 0.5) per encounter number, vs a uniform-prior baseline; prints `[demo] RESULT: PASS|FAIL`.
- `docker/run_demo.sh`: default CMD.
