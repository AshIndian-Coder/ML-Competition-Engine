from __future__ import annotations

import importlib.util
import os
import random

import numpy as np


def seed_everything(seed: int = 42, deterministic: bool = True) -> dict[str, int | bool]:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch_seeded = False
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            if deterministic:
                if hasattr(torch, "use_deterministic_algorithms"):
                    torch.use_deterministic_algorithms(True, warn_only=True)
                if hasattr(torch.backends, "cudnn"):
                    torch.backends.cudnn.deterministic = True
                    torch.backends.cudnn.benchmark = False
            torch_seeded = True
        except Exception:
            torch_seeded = False
    return {
        "seed": seed,
        "deterministic": deterministic,
        "torch_seeded": torch_seeded,
    }
