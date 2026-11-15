"""Pick the fastest available compute device and configure CPU threads.

Order for ``auto``:

1. ``cuda`` – NVIDIA GPUs (CUDA build of PyTorch) and AMD GPUs on Linux
   (ROCm build of PyTorch, which reports through the same CUDA API);
2. ``directml`` – any DirectX 12 GPU on Windows (AMD, Intel, NVIDIA) when the
   optional ``torch-directml`` package is installed;
3. ``mps`` – Apple Silicon GPUs;
4. ``cpu`` – every logical core (measured ~20% faster than physical-only on a
   4-core/8-thread laptop for this model).
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ComputeDevice:
    kind: str  # cuda | directml | mps | cpu
    name: str
    torch_device: Any  # torch.device or DirectML device object

    @property
    def is_gpu(self) -> bool:
        return self.kind != "cpu"

    @property
    def ctc_on_device(self) -> bool:
        # DirectML/MPS lack a CTC loss kernel; compute it on the CPU instead.
        return self.kind in {"cuda", "cpu"}

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "threads": torch.get_num_threads()}


def configure_cpu_threads(requested: int = 0) -> int:
    threads = requested if requested > 0 else (os.cpu_count() or 4)
    with contextlib.suppress(RuntimeError):  # already configured elsewhere
        torch.set_num_threads(threads)
    return torch.get_num_threads()


def _directml() -> ComputeDevice | None:
    try:
        import torch_directml  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001 - optional dependency
        return None
    try:
        if torch_directml.device_count() < 1:
            return None
        return ComputeDevice(
            "directml", str(torch_directml.device_name(0)), torch_directml.device(0)
        )
    except Exception:  # noqa: BLE001 - driver issues
        return None


@lru_cache(maxsize=4)
def select_device(preference: str = "auto", threads: int = 0) -> ComputeDevice:
    configure_cpu_threads(threads)
    preference = (preference or "auto").lower()
    cpu = ComputeDevice("cpu", f"CPU ({os.cpu_count()} threads)", torch.device("cpu"))
    if preference == "cpu":
        return cpu
    if preference in {"auto", "cuda"} and torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        rocm = getattr(torch.version, "hip", None)
        logger.info("Using GPU %s (%s)", name, "ROCm" if rocm else "CUDA")
        return ComputeDevice("cuda", name, torch.device("cuda"))
    if preference in {"auto", "directml"}:
        dml = _directml()
        if dml is not None:
            logger.info("Using DirectML GPU %s", dml.name)
            return dml
    mps = getattr(torch.backends, "mps", None)
    if preference in {"auto", "mps"} and mps is not None and mps.is_available():
        return ComputeDevice("mps", "Apple GPU", torch.device("mps"))
    if preference not in {"auto", "cpu"}:
        logger.warning("Requested device %s is not available; using CPU", preference)
    return cpu
