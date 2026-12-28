"""Local GPU / accelerator device resolution for PyTorch backends.

Supports NVIDIA CUDA, AMD ROCm/HIP (which aliases ``torch.cuda`` on Windows and Linux),
Intel XPU, Apple MPS, optional Windows DirectML (``torch_directml``), and CPU fallback.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import torch


def resolve_device(preferred: str | torch.device | None = None) -> torch.device:
    """Resolve the best available PyTorch compute device.

    Parameters
    ----------
    preferred:
        Optional explicit device specification (e.g. ``"cpu"``, ``"cuda"``,
        ``"cuda:0"``, ``"directml"``, ``"auto"``, or a ``torch.device``).
        When ``None`` or ``"auto"``, automatically selects the fastest local
        backend in priority order: CUDA/ROCm -> XPU -> MPS -> DirectML -> CPU.
    """
    if isinstance(preferred, torch.device):
        return preferred

    if preferred is not None:
        normalized = preferred.strip().lower()
        if normalized and normalized != "auto":
            if normalized in {"dml", "directml", "privateuseone"}:
                if importlib.util.find_spec("torch_directml") is None:
                    raise RuntimeError(
                        "Requested DirectML device, but 'torch_directml' is not installed."
                    )
                import torch_directml  # type: ignore[import-not-found]

                return torch_directml.device()
            return torch.device(preferred)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    if importlib.util.find_spec("torch_directml") is not None:
        try:
            import torch_directml  # type: ignore[import-not-found]

            return torch_directml.device()
        except Exception:
            pass

    return torch.device("cpu")


def device_summary(device: str | torch.device | None = None) -> dict[str, Any]:
    """Return structured metadata describing the active PyTorch device."""
    dev = resolve_device(device)
    hip_version = getattr(torch.version, "hip", None)
    dev_type = dev.type

    if dev_type == "cuda":
        backend = "rocm" if hip_version is not None else "cuda"
        try:
            idx = dev.index if dev.index is not None else 0
            name = torch.cuda.get_device_name(idx)
        except Exception:
            name = "CUDA/ROCm GPU"
    elif dev_type == "xpu":
        backend = "xpu"
        try:
            idx = dev.index if dev.index is not None else 0
            name = torch.xpu.get_device_name(idx)
        except Exception:
            name = "Intel XPU"
    elif dev_type == "mps":
        backend = "mps"
        name = "Apple Metal Performance Shaders"
    elif dev_type == "privateuseone":
        backend = "directml"
        name = "Windows DirectML GPU"
    else:
        backend = "cpu"
        name = "CPU"

    return {
        "device": str(dev),
        "backend": backend,
        "name": name,
        "torch_version": torch.__version__,
        "hip_version": hip_version,
        "cuda_available": bool(torch.cuda.is_available()),
    }
