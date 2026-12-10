# Topography-aware Gas Source Localization (ICRA 2025) - OSRR replication image.
#
# The upstream code is four Google Colab notebooks (train/*.ipynb). docker/gsl_common.py holds
# the notebooks' dataset / U-Net / loss code (unchanged logic, Drive paths replaced, Python
# pixel loops vectorised), docker/train.py the GSL_train.ipynb loop, docker/evaluate.py the
# GSLInference.ipynb inference plus the paper's Fig. 5 metrics.
#
# Build:
#   docker build --progress=plain -t osrr/chtiansweet__topography-aware-gas-source-localization:demo .
# Demo (evaluates the four released U-Nets in model/ on the 12 held-out trials, GPU or CPU):
#   docker run --rm --gpus all --name osrr_gsl osrr/chtiansweet__topography-aware-gas-source-localization:demo
# Retrain with the paper's schedule (100 epochs, batch 8, lr 1e-5), then evaluate:
#   docker run --rm --gpus all --shm-size=2g -v <out>:/out --name osrr_gsl_train \
#     osrr/chtiansweet__topography-aware-gas-source-localization:demo \
#     python3 docker/train.py --out /out --epochs 100
#   docker run --rm --gpus all -v <out>:/out osrr/chtiansweet__topography-aware-gas-source-localization:demo \
#     python3 docker/evaluate.py /out/unet_final.pth
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN pip install --no-cache-dir scipy==1.14.1 scikit-learn==1.5.2 matplotlib==3.9.2

WORKDIR /workspace/gsl
COPY data/ data/
COPY model/ model/
COPY train/ train/
COPY README.md ./
COPY docker/ docker/

CMD ["bash", "docker/run_demo.sh"]
