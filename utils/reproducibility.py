import os
import random

import numpy as np
import torch


DEFAULT_CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def set_global_seed(seed, deterministic=True, cudnn_benchmark=False, cudnn_deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
        torch.backends.cudnn.deterministic = bool(cudnn_deterministic)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", DEFAULT_CUBLAS_WORKSPACE_CONFIG)

    try:
        torch.use_deterministic_algorithms(bool(deterministic))
    except Exception:
        pass

    os.environ["PYTHONHASHSEED"] = str(seed)


def summarize_repro_state(seed, deterministic=True, cudnn_benchmark=False, cudnn_deterministic=True):
    return {
        "seed": int(seed),
        "deterministic": bool(deterministic),
        "cudnn_benchmark": bool(cudnn_benchmark),
        "cudnn_deterministic": bool(cudnn_deterministic),
        "cuda_available": torch.cuda.is_available(),
    }
