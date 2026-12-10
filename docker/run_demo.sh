#!/usr/bin/env bash
# Default demo: evaluate the four released U-Nets (model/*.pth) on the 12 held-out trials.
set -e
cd "$(dirname "$0")/.."
python3 -c "import torch; print('[demo] torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python3 docker/evaluate.py model/unet_model_final.pth model/unet_model_final_1.pth \
  model/unet_model_final_2.pth model/unet_model_final_3.pth "$@"
