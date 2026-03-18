from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


@dataclass
class Config:
    seed: int = 42
    outdir: str = "wave_pinn_results"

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
    n_data: int = 300

    # Loss weights
    w_pde: float = 1.0
    w_bc: float = 10.0
    w_ic_u: float = 10.0
    w_ic_ut: float = 1.0
    w_data: float = 5.0
    use_data_loss: bool = True

    # Optimizer
    adam_epochs: int = 3000
    adam_lr: float = 1e-3
    use_scheduler: bool = True
    grad_clip: float = 1.0
    log_every: int = 200

    slice_times: Tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)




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


def initial_displacement(x: np.ndarray) -> np.ndarray:
    return np.sin(np.pi * x)


def initial_velocity(x: np.ndarray) -> np.ndarray:
    return np.zeros_like(x)


def exact_solution(x: np.ndarray, t: np.ndarray, v: float) -> np.ndarray:
    X, T = np.meshgrid(x, t)
    return np.sin(np.pi * X) * np.cos(np.pi * v * T)



def solve_wave_fdm(cfg: Config) -> Dict[str, np.ndarray | float | int]:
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

    # Initial condition
    U[0, :] = initial_displacement(x)
    U[0, 0] = 0.0
    U[0, -1] = 0.0
    g = initial_velocity(x)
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

    U_exact = exact_solution(x, t, cfg.v)
    fdm_rel_l2_vs_exact = float(np.linalg.norm(U - U_exact) / np.linalg.norm(U_exact))
    fdm_max_abs_vs_exact = float(np.max(np.abs(U - U_exact)))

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
    }



class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_layers: int, width: int):
        super().__init__()
        layers: List[nn.Module] = []
        layers.append(nn.Linear(in_dim, width))
        layers.append(nn.Tanh())
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(width, width))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(width, out_dim))
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]


def to_tensor(a: np.ndarray, device: torch.device, requires_grad: bool = False) -> torch.Tensor:
    return torch.tensor(a, dtype=torch.float32, device=device, requires_grad=requires_grad)


def stack_xt(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.column_stack([x.reshape(-1), t.reshape(-1)])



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

    # Boundary conditions u(0,t)=u(1,t)=0
    xt_b0, xt_b1 = sample_boundary(cfg, device)
    ub0 = model(xt_b0)
    ub1 = model(xt_b1)
    loss_bc = torch.mean(ub0**2) + torch.mean(ub1**2)

    xt_0 = sample_initial(cfg, device)
    u0_pred = model(xt_0)
    x0 = xt_0[:, 0:1]
    u0_true = torch.sin(math.pi * x0)
    loss_ic_u = torch.mean((u0_pred - u0_true) ** 2)

    du0 = grad(u0_pred, xt_0)
    ut0_pred = du0[:, 1:2]
    loss_ic_ut = torch.mean(ut0_pred**2)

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
        losses = compute_losses(model, cfg, device, sparse_data)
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


@torch.no_grad()
def predict_on_grid(
    model: nn.Module,
    x: np.ndarray,
    t: np.ndarray,
    device: torch.device,
    chunk_size: int = 8192,
) -> np.ndarray:
    model.eval()
    X, T = np.meshgrid(x, t)
    xt = np.column_stack([X.reshape(-1), T.reshape(-1)])

    preds = []
    for start in range(0, len(xt), chunk_size):
        end = min(start + chunk_size, len(xt))
        xt_chunk = to_tensor(xt[start:end], device=device, requires_grad=False)
        preds.append(model(xt_chunk).cpu().numpy())

    u = np.vstack(preds).reshape(len(t), len(x))
    return u


def save_heatmap(
    data: np.ndarray,
    x: np.ndarray,
    t: np.ndarray,
    title: str,
    cbar_label: str,
    path: Path,
) -> None:
    plt.figure(figsize=(8, 5.5))
    im = plt.imshow(
        data,
        extent=[x.min(), x.max(), t.min(), t.max()],
        origin="lower",
        aspect="auto",
    )
    plt.xlabel(r"$x$")
    plt.ylabel(r"$t$")
    plt.title(title)
    cbar = plt.colorbar(im)
    cbar.set_label(cbar_label)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def save_comparison_slices(
    x: np.ndarray,
    t: np.ndarray,
    U_fdm: np.ndarray,
    U_pinn: np.ndarray,
    slice_times: Tuple[float, ...],
    path: Path,
) -> None:
    plt.figure(figsize=(9, 6))
    for ts in slice_times:
        idx = int(np.argmin(np.abs(t - ts)))
        plt.plot(x, U_fdm[idx], linewidth=2, label=fr"FDM, $t={t[idx]:.3f}$")
        plt.plot(x, U_pinn[idx], linestyle="--", linewidth=2, label=fr"PINN, $t={t[idx]:.3f}$")
    plt.xlabel(r"$x$")
    plt.ylabel(r"$u(x,t)$")
    plt.title("FDM vs PINN at selected time slices")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def save_loss_history(history: Dict[str, List[float]], path: Path) -> None:
    plt.figure(figsize=(8, 5.5))
    keys = ["total", "pde", "bc", "ic_u", "ic_ut"]
    if any(v > 0 for v in history.get("data", [])):
        keys.append("data")
    for key in keys:
        plt.semilogy(history[key], label=key)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training loss history")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def write_summary(
    cfg: Config,
    fdm: Dict[str, np.ndarray | float | int],
    history: Dict[str, List[float]],
    metrics: Dict[str, float],
    device: torch.device,
    outdir: Path,
) -> None:
    summary = {
        "device": str(device),
        "config": asdict(cfg),
        "fdm": {
            "dx": fdm["dx"],
            "dt": fdm["dt"],
            "nt": fdm["nt"],
            "cfl": fdm["cfl"],
            "fdm_rel_l2_vs_exact": fdm["fdm_rel_l2_vs_exact"],
            "fdm_max_abs_vs_exact": fdm["fdm_max_abs_vs_exact"],
        },
        "training": {
            "final_total_loss": history["total"][-1],
            "final_pde_loss": history["pde"][-1],
            "final_bc_loss": history["bc"][-1],
            "final_ic_u_loss": history["ic_u"][-1],
            "final_ic_ut_loss": history["ic_ut"][-1],
            "final_data_loss": history["data"][-1],
        },
        "metrics": metrics,
    }

    with open(outdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report_lines = [
        "Wave PINN run summary",
        "====================",
        "",
        f"Device: {device}",
        f"Domain: x in [{cfg.x_min}, {cfg.x_max}], t in [{cfg.t_min}, {cfg.t_max}]",
        f"Wave speed v: {cfg.v}",
        f"FDM nx: {cfg.nx}",
        f"FDM nt: {fdm['nt']}",
        f"dx: {fdm['dx']:.6f}",
        f"dt: {fdm['dt']:.6f}",
        f"CFL number: {fdm['cfl']:.6f}",
        "",
        "PINN setup",
        "----------",
        f"Hidden layers: {cfg.hidden_layers}",
        f"Width: {cfg.width}",
        f"Adam epochs: {cfg.adam_epochs}",
        f"Adam learning rate: {cfg.adam_lr}",
        f"Collocation points per epoch: {cfg.n_collocation}",
        f"Boundary points per epoch: {cfg.n_boundary}",
        f"Initial points per epoch: {cfg.n_initial}",
        f"Sparse data points: {cfg.n_data if cfg.use_data_loss else 0}",
        "",
        "Loss weights",
        "------------",
        f"w_pde  = {cfg.w_pde}",
        f"w_bc   = {cfg.w_bc}",
        f"w_ic_u = {cfg.w_ic_u}",
        f"w_ic_ut= {cfg.w_ic_ut}",
        f"w_data = {cfg.w_data if cfg.use_data_loss else 0.0}",
        "",
        "Results",
        "-------",
        f"Relative L2 error (PINN vs FDM): {metrics['rel_l2_pinn_vs_fdm']:.6e}",
        f"Maximum absolute error (PINN vs FDM): {metrics['max_abs_pinn_vs_fdm']:.6e}",
        f"Mean absolute error (PINN vs FDM): {metrics['mean_abs_pinn_vs_fdm']:.6e}",
        f"Final total loss: {history['total'][-1]:.6e}",
    ]

    with open(outdir / "report_numbers.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="PINN for the 1D wave equation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="wave_pinn_results")

    parser.add_argument("--v", type=float, default=1.0)
    parser.add_argument("--t-max", type=float, default=1.0)
    parser.add_argument("--nx", type=int, default=101)
    parser.add_argument("--cfl-target", type=float, default=0.9)

    parser.add_argument("--hidden-layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=64)

    parser.add_argument("--n-collocation", type=int, default=1500)
    parser.add_argument("--n-boundary", type=int, default=200)
    parser.add_argument("--n-initial", type=int, default=200)
    parser.add_argument("--n-data", type=int, default=300)

    parser.add_argument("--w-pde", type=float, default=1.0)
    parser.add_argument("--w-bc", type=float, default=10.0)
    parser.add_argument("--w-ic-u", type=float, default=10.0)
    parser.add_argument("--w-ic-ut", type=float, default=1.0)
    parser.add_argument("--w-data", type=float, default=5.0)
    parser.add_argument("--no-data-loss", action="store_true")

    parser.add_argument("--adam-epochs", type=int, default=3000)
    parser.add_argument("--adam-lr", type=float, default=1e-3)
    parser.add_argument("--no-scheduler", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=200)

    args = parser.parse_args()

    return Config(
        seed=args.seed,
        outdir=args.outdir,
        v=args.v,
        t_max=args.t_max,
        nx=args.nx,
        cfl_target=args.cfl_target,
        hidden_layers=args.hidden_layers,
        width=args.width,
        n_collocation=args.n_collocation,
        n_boundary=args.n_boundary,
        n_initial=args.n_initial,
        n_data=args.n_data,
        w_pde=args.w_pde,
        w_bc=args.w_bc,
        w_ic_u=args.w_ic_u,
        w_ic_ut=args.w_ic_ut,
        w_data=args.w_data,
        use_data_loss=not args.no_data_loss,
        adam_epochs=args.adam_epochs,
        adam_lr=args.adam_lr,
        use_scheduler=not args.no_scheduler,
        grad_clip=args.grad_clip,
        log_every=args.log_every,
    )


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outdir = ensure_dir(cfg.outdir)
    figures_dir = ensure_dir(outdir / "figures")
    arrays_dir = ensure_dir(outdir / "arrays")
    model_dir = ensure_dir(outdir / "model")

    print("=" * 70)
    print("Wave-equation PINN assignment script")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Output directory: {outdir}")

    # FDM benchmark
    print("\n[1/4] Solving the FDM benchmark...")
    fdm = solve_wave_fdm(cfg)
    x = np.asarray(fdm["x"])
    t = np.asarray(fdm["t"])
    U_fdm = np.asarray(fdm["U"])
    print(
        f"FDM done. nx={cfg.nx}, nt={fdm['nt']}, dx={fdm['dx']:.4e}, "
        f"dt={fdm['dt']:.4e}, CFL={fdm['cfl']:.4f}"
    )

    # Build and train PINN
    print("\n[2/4] Building and training the PINN...")
    model = MLP(in_dim=2, out_dim=1, hidden_layers=cfg.hidden_layers, width=cfg.width).to(device)
    history = train_pinn(model, cfg, fdm, device)
    torch.save(model.state_dict(), model_dir / "wave_pinn_model.pt")

    print("\n[3/4] Evaluating the PINN on the full grid...")
    U_pinn = predict_on_grid(model, x, t, device=device)
    abs_err = np.abs(U_pinn - U_fdm)

    rel_l2 = float(np.linalg.norm(U_pinn - U_fdm) / np.linalg.norm(U_fdm))
    max_abs = float(np.max(abs_err))
    mean_abs = float(np.mean(abs_err))

    metrics = {
        "rel_l2_pinn_vs_fdm": rel_l2,
        "max_abs_pinn_vs_fdm": max_abs,
        "mean_abs_pinn_vs_fdm": mean_abs,
    }

    print(f"Relative L2 error  : {rel_l2:.6e}")
    print(f"Maximum abs. error : {max_abs:.6e}")
    print(f"Mean abs. error    : {mean_abs:.6e}")
    print("\n[4/4] Saving arrays, figures, and summary files...")
    np.savez(
        arrays_dir / "wave_pinn_arrays.npz",
        x=x,
        t=t,
        U_fdm=U_fdm,
        U_pinn=U_pinn,
        abs_err=abs_err,
        U_exact=np.asarray(fdm["U_exact"]),
    )

    save_heatmap(U_fdm, x, t, "FDM reference solution", r"$u(x,t)$", figures_dir / "fdm_solution.png")
    save_heatmap(U_pinn, x, t, "PINN prediction", r"$u(x,t)$", figures_dir / "pinn_solution.png")
    save_heatmap(abs_err, x, t, "Absolute error", r"$|u_{\mathrm{PINN}}-u_{\mathrm{FDM}}|$", figures_dir / "abs_error.png")
    save_comparison_slices(x, t, U_fdm, U_pinn, cfg.slice_times, figures_dir / "comparison_slices.png")
    save_loss_history(history, figures_dir / "loss_history.png")

    write_summary(cfg, fdm, history, metrics, device, outdir)

    print("\nDone.")
    print(f"Main figures: {figures_dir}")
    print(f"Summary text: {outdir / 'report_numbers.txt'}")
    print(f"Summary JSON: {outdir / 'summary.json'}")


if __name__ == "__main__":
    main()
