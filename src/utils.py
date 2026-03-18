from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import torch


@dataclass
class Config:
    seed: int = 42
    outdir: str = "results/default"

    # PDE/domain
    x_min: float = 0.0
    x_max: float = 1.0
    t_min: float = 0.0
    t_max: float = 1.0
    v: float = 1.0

    # FDM grid
    nx: int = 101
    cfl_target: float = 0.9

    # PINN architecture
    hidden_layers: int = 4
    width: int = 64

    n_collocation: int = 1500
    n_boundary: int = 200
    n_initial: int = 200
    n_data: int = 0

    # Loss weights
    w_pde: float = 1.0
    w_bc: float = 10.0
    w_ic_u: float = 10.0
    w_ic_ut: float = 1.0
    w_data: float = 0.0
    use_data_loss: bool = False

    # Optimizer
    adam_epochs: int = 3000
    adam_lr: float = 1e-3
    use_scheduler: bool = True
    grad_clip: float = 1.0
    log_every: int = 200

    slice_times: Tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)


@dataclass
class WaveCase:
    name: str
    initial_displacement_np: Callable[[np.ndarray], np.ndarray]
    initial_velocity_np: Callable[[np.ndarray], np.ndarray]
    initial_displacement_torch: Callable[[torch.Tensor], torch.Tensor]
    initial_velocity_torch: Callable[[torch.Tensor], torch.Tensor]
    exact_solution_np: Callable[[np.ndarray, np.ndarray, float], np.ndarray]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_tensor(
    a: np.ndarray,
    device: torch.device,
    requires_grad: bool = False,
) -> torch.Tensor:
    return torch.tensor(a, dtype=torch.float32, device=device, requires_grad=requires_grad)


def build_case1_single_mode() -> WaveCase:
    def initial_displacement_np(x: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x)

    def initial_velocity_np(x: np.ndarray) -> np.ndarray:
        return np.zeros_like(x)

    def initial_displacement_torch(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(math.pi * x)

    def initial_velocity_torch(x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    def exact_solution_np(x: np.ndarray, t: np.ndarray, v: float) -> np.ndarray:
        X, T = np.meshgrid(x, t)
        return np.sin(np.pi * X) * np.cos(np.pi * v * T)

    return WaveCase(
        name="case1_single_mode",
        initial_displacement_np=initial_displacement_np,
        initial_velocity_np=initial_velocity_np,
        initial_displacement_torch=initial_displacement_torch,
        initial_velocity_torch=initial_velocity_torch,
        exact_solution_np=exact_solution_np,
    )


def build_case2_multi_mode() -> WaveCase:
    def initial_displacement_np(x: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x) + 0.5 * np.sin(3.0 * np.pi * x)

    def initial_velocity_np(x: np.ndarray) -> np.ndarray:
        return np.zeros_like(x)

    def initial_displacement_torch(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(math.pi * x) + 0.5 * torch.sin(3.0 * math.pi * x)

    def initial_velocity_torch(x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    def exact_solution_np(x: np.ndarray, t: np.ndarray, v: float) -> np.ndarray:
        X, T = np.meshgrid(x, t)
        return (
            np.sin(np.pi * X) * np.cos(np.pi * v * T)
            + 0.5 * np.sin(3.0 * np.pi * X) * np.cos(3.0 * np.pi * v * T)
        )

    return WaveCase(
        name="case2_multi_mode",
        initial_displacement_np=initial_displacement_np,
        initial_velocity_np=initial_velocity_np,
        initial_displacement_torch=initial_displacement_torch,
        initial_velocity_torch=initial_velocity_torch,
        exact_solution_np=exact_solution_np,
    )
