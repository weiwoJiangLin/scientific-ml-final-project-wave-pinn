from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .pinn_model import grad
from .utils import Config, WaveCase, to_tensor


def sample_interior(cfg: Config, device: torch.device) -> torch.Tensor:
    x = np.random.uniform(cfg.x_min, cfg.x_max, size=(cfg.n_collocation, 1))
    t = np.random.uniform(cfg.t_min, cfg.t_max, size=(cfg.n_collocation, 1))
    xt = np.hstack([x, t])
    return to_tensor(xt, device=device, requires_grad=True)


def sample_boundary(cfg: Config, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    t = np.random.uniform(cfg.t_min, cfg.t_max, size=(cfg.n_boundary, 1))
    x_left = np.full_like(t, cfg.x_min)
    x_right = np.full_like(t, cfg.x_max)
    xt_left = np.hstack([x_left, t])
    xt_right = np.hstack([x_right, t])
    return (
        to_tensor(xt_left, device=device, requires_grad=False),
        to_tensor(xt_right, device=device, requires_grad=False),
    )


def sample_initial(cfg: Config, device: torch.device) -> torch.Tensor:
    x = np.random.uniform(cfg.x_min, cfg.x_max, size=(cfg.n_initial, 1))
    t = np.zeros_like(x)
    xt = np.hstack([x, t])
    return to_tensor(xt, device=device, requires_grad=True)


def prepare_sparse_data(
    cfg: Config,
    fdm: Dict[str, np.ndarray | float | int],
    device: torch.device,
) -> Dict[str, torch.Tensor] | None:
    if (not cfg.use_data_loss) or cfg.w_data <= 0.0 or cfg.n_data <= 0:
        return None

    x = np.asarray(fdm["x"])
    t = np.asarray(fdm["t"])
    U = np.asarray(fdm["U"])
    ii = np.arange(1, len(t))
    jj = np.arange(1, len(x) - 1)
    TT, XX = np.meshgrid(ii, jj, indexing="ij")
    flat_pairs = np.column_stack([TT.reshape(-1), XX.reshape(-1)])

    if cfg.n_data > len(flat_pairs):
        chosen = flat_pairs
    else:
        idx = np.random.choice(len(flat_pairs), size=cfg.n_data, replace=False)
        chosen = flat_pairs[idx]

    t_idx = chosen[:, 0]
    x_idx = chosen[:, 1]

    xt = np.column_stack([x[x_idx], t[t_idx]])
    y = U[t_idx, x_idx][:, None]

    return {
        "xt": to_tensor(xt, device=device, requires_grad=False),
        "u": to_tensor(y, device=device, requires_grad=False),
    }


def compute_losses(
    model: nn.Module,
    cfg: Config,
    case: WaveCase,
    device: torch.device,
    sparse_data: Dict[str, torch.Tensor] | None,
) -> Dict[str, torch.Tensor]:
    xt_r = sample_interior(cfg, device)
    u_r = model(xt_r)
    du_r = grad(u_r, xt_r)
    u_x = du_r[:, 0:1]
    u_t = du_r[:, 1:2]
    d2u_x = grad(u_x, xt_r)[:, 0:1]
    d2u_t = grad(u_t, xt_r)[:, 1:2]
    residual = d2u_t - (cfg.v**2) * d2u_x
    loss_pde = torch.mean(residual**2)

    xt_b0, xt_b1 = sample_boundary(cfg, device)
    ub0 = model(xt_b0)
    ub1 = model(xt_b1)
    loss_bc = torch.mean(ub0**2) + torch.mean(ub1**2)

    xt_0 = sample_initial(cfg, device)
    u0_pred = model(xt_0)
    x0 = xt_0[:, 0:1]
    u0_true = case.initial_displacement_torch(x0)
    loss_ic_u = torch.mean((u0_pred - u0_true) ** 2)

    du0 = grad(u0_pred, xt_0)
    ut0_pred = du0[:, 1:2]
    ut0_true = case.initial_velocity_torch(x0)
    loss_ic_ut = torch.mean((ut0_pred - ut0_true) ** 2)

    if sparse_data is not None:
        u_data_pred = model(sparse_data["xt"])
        loss_data = torch.mean((u_data_pred - sparse_data["u"]) ** 2)
    else:
        loss_data = torch.zeros(1, device=device).squeeze()

    total = (
        cfg.w_pde * loss_pde
        + cfg.w_bc * loss_bc
        + cfg.w_ic_u * loss_ic_u
        + cfg.w_ic_ut * loss_ic_ut
        + cfg.w_data * loss_data
    )

    return {
        "total": total,
        "pde": loss_pde,
        "bc": loss_bc,
        "ic_u": loss_ic_u,
        "ic_ut": loss_ic_ut,
        "data": loss_data,
    }


def train_pinn(
    model: nn.Module,
    cfg: Config,
    case: WaveCase,
    fdm: Dict[str, np.ndarray | float | int],
    device: torch.device,
) -> Dict[str, List[float]]:
    model.train()

    sparse_data = prepare_sparse_data(cfg, fdm, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.adam_lr)
    if cfg.use_scheduler:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[max(1, cfg.adam_epochs // 2), max(1, 3 * cfg.adam_epochs // 4)],
            gamma=0.3,
        )
    else:
        scheduler = None

    history: Dict[str, List[float]] = {
        "total": [],
        "pde": [],
        "bc": [],
        "ic_u": [],
        "ic_ut": [],
        "data": [],
        "lr": [],
    }

    for epoch in range(1, cfg.adam_epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = compute_losses(model, cfg, case, device, sparse_data)
        losses["total"].backward()

        if cfg.grad_clip is not None and cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        for key in ["total", "pde", "bc", "ic_u", "ic_ut", "data"]:
            history[key].append(float(losses[key].detach().cpu().item()))
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        if epoch == 1 or epoch % cfg.log_every == 0 or epoch == cfg.adam_epochs:
            print(
                f"Epoch {epoch:5d}/{cfg.adam_epochs} | "
                f"total={history['total'][-1]:.4e} | "
                f"pde={history['pde'][-1]:.4e} | "
                f"bc={history['bc'][-1]:.4e} | "
                f"ic_u={history['ic_u'][-1]:.4e} | "
                f"ic_ut={history['ic_ut'][-1]:.4e} | "
                f"data={history['data'][-1]:.4e} | "
                f"lr={history['lr'][-1]:.2e}"
            )

    return history
