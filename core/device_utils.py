"""
Модуль керування обчислювальним пристроєм (CPU / CUDA / MPS).
За замовчуванням обирається безпечний 'cpu' для стабільної роботи на macOS,
із можливістю перемикання через CLI (--device) або в графічному інтерфейсі.
"""

import platform
from typing import List

import torch


def get_available_devices() -> List[str]:
    """Повертає список доступних обчислювальних пристроїв у системі."""
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        devices.append("mps")
    return devices


def resolve_device(requested: str = "cpu") -> str:
    """
    Перевіряє коректність вибраного пристрою.
    Якщо запитаний пристрій недоступний, повертає безпечний 'cpu'.
    """
    req = (requested or "cpu").strip().lower()
    if req in ("0", "gpu", "cuda"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
        return "cpu"
    return "cpu"


def get_default_safe_device() -> str:
    """
    Повертає безпечний пристрій за замовчуванням:
    'cpu' на macOS (захист від нестабільності MPS у нових збірках PyTorch),
    'cuda' за наявності NVIDIA GPU на Linux/Windows, інакше 'cpu'.
    """
    if platform.system() == "Darwin":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
