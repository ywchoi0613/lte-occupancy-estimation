"""
config/device.py: compute device for the LSTM models.

The device depends on the machine, so it is read from environment variables
(CUDA_VISIBLE_DEVICES, LTE_GPU_INDEX) and kept out of the experiment configuration.
The XGB models run on the CPU, which is the XGBoost default.
"""
from __future__ import annotations

import os

import torch

GPU_INDEX = int(os.environ.get("LTE_GPU_INDEX", 0))
USE_CUDA = torch.cuda.is_available()

if USE_CUDA:
    _n = torch.cuda.device_count()
    if GPU_INDEX >= _n:
        print(f"WARN requested cuda:{GPU_INDEX} but only {_n} GPU(s) visible; using cuda:0")
        GPU_INDEX = 0
    DEVICE = torch.device(f"cuda:{GPU_INDEX}")
    print(f"CUDA available: True  | GPUs: {_n}  | using {DEVICE} "
          f"({torch.cuda.get_device_name(GPU_INDEX)})")
else:
    DEVICE = torch.device("cpu")
    print("CUDA available: False | using CPU")
