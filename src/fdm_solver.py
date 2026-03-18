from __future__ import annotations

import math
from typing import Dict

import numpy as np

from .utils import Config, WaveCase


def solve_wave_fdm(cfg: Config, case: WaveCase) -> Dict[str, np.ndarray | float | int]:
    Lx = cfg.x_max - cfg.x_min
    T = cfg.t_max - cfg.t_min

    x = np.linspace(cfg.x_min, cfg.x_max, cfg.nx)
    dx = Lx / (cfg.nx - 1)

    dt_target = cfg.cfl_target * dx / cfg.v
    nt = int(math.ceil(T / dt_target)) + 1
    t = np.linspace(cfg.t_min, cfg.t_max, nt)
    dt = T / (nt - 1)

    cfl = cfg.v * dt / dx
    if cfl > 1.0 + 1e-12:
        raise ValueError(
            f"Unstable FDM setup: CFL = {cfl:.6f} > 1. "
            "Increase nx or reduce cfl_target."
        )

    U = np.zeros((nt, cfg.nx), dtype=np.float64)

    U[0, :] = case.initial_displacement_np(x)
    U[0, 0] = 0.0
    U[0, -1] = 0.0
    g = case.initial_velocity_np(x)
    r2 = cfl**2
    U[1, 1:-1] = (
        U[0, 1:-1]
        + dt * g[1:-1]
        + 0.5 * r2 * (U[0, 2:] - 2.0 * U[0, 1:-1] + U[0, :-2])
    )
    U[1, 0] = 0.0
    U[1, -1] = 0.0

    for n in range(1, nt - 1):
        U[n + 1, 1:-1] = (
            2.0 * U[n, 1:-1]
            - U[n - 1, 1:-1]
            + r2 * (U[n, 2:] - 2.0 * U[n, 1:-1] + U[n, :-2])
        )
        U[n + 1, 0] = 0.0
        U[n + 1, -1] = 0.0

    U_exact = case.exact_solution_np(x, t, cfg.v)
    abs_err = np.abs(U - U_exact)
    fdm_rel_l2_vs_exact = float(np.linalg.norm(U - U_exact) / np.linalg.norm(U_exact))
    fdm_max_abs_vs_exact = float(np.max(abs_err))
    fdm_mean_abs_vs_exact = float(np.mean(abs_err))

    return {
        "x": x,
        "t": t,
        "U": U,
        "dx": float(dx),
        "dt": float(dt),
        "nt": int(nt),
        "cfl": float(cfl),
        "U_exact": U_exact,
        "fdm_rel_l2_vs_exact": fdm_rel_l2_vs_exact,
        "fdm_max_abs_vs_exact": fdm_max_abs_vs_exact,
        "fdm_mean_abs_vs_exact": fdm_mean_abs_vs_exact,
    }
