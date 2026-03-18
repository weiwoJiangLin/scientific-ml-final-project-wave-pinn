from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from .utils import Config, WaveCase, ensure_dir, to_tensor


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


def compute_metrics(U_pred: np.ndarray, U_true: np.ndarray) -> Dict[str, float]:
    abs_err = np.abs(U_pred - U_true)
    rel_l2 = float(np.linalg.norm(U_pred - U_true) / np.linalg.norm(U_true))
    return {
        "rel_l2": rel_l2,
        "max_abs": float(np.max(abs_err)),
        "mean_abs": float(np.mean(abs_err)),
    }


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
    U_exact: np.ndarray,
    U_fdm: np.ndarray,
    U_pinn: np.ndarray,
    slice_times: Tuple[float, ...],
    path: Path,
) -> None:
    plt.figure(figsize=(9, 6))
    for ts in slice_times:
        idx = int(np.argmin(np.abs(t - ts)))
        plt.plot(x, U_exact[idx], linewidth=2, label=fr"Exact, $t={t[idx]:.3f}$")
        plt.plot(x, U_fdm[idx], linestyle="-.", linewidth=2, label=fr"FDM, $t={t[idx]:.3f}$")
        plt.plot(x, U_pinn[idx], linestyle="--", linewidth=2, label=fr"PINN, $t={t[idx]:.3f}$")
    plt.xlabel(r"$x$")
    plt.ylabel(r"$u(x,t)$")
    plt.title("Exact vs FDM vs PINN at selected time slices")
    plt.legend(ncol=3)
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
    case: WaveCase,
    fdm: Dict[str, np.ndarray | float | int],
    history: Dict[str, List[float]],
    metrics: Dict[str, Dict[str, float]],
    device: torch.device,
    outdir: Path,
) -> None:
    summary = {
        "device": str(device),
        "case": case.name,
        "config": asdict(cfg),
        "fdm": {
            "dx": fdm["dx"],
            "dt": fdm["dt"],
            "nt": fdm["nt"],
            "cfl": fdm["cfl"],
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
        f"Case: {case.name}",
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
        f"Relative L2 error (FDM vs exact): {metrics['fdm_vs_exact']['rel_l2']:.6e}",
        f"Maximum absolute error (FDM vs exact): {metrics['fdm_vs_exact']['max_abs']:.6e}",
        f"Mean absolute error (FDM vs exact): {metrics['fdm_vs_exact']['mean_abs']:.6e}",
        f"Relative L2 error (PINN vs exact): {metrics['pinn_vs_exact']['rel_l2']:.6e}",
        f"Maximum absolute error (PINN vs exact): {metrics['pinn_vs_exact']['max_abs']:.6e}",
        f"Mean absolute error (PINN vs exact): {metrics['pinn_vs_exact']['mean_abs']:.6e}",
        f"Relative L2 error (PINN vs FDM): {metrics['pinn_vs_fdm']['rel_l2']:.6e}",
        f"Maximum absolute error (PINN vs FDM): {metrics['pinn_vs_fdm']['max_abs']:.6e}",
        f"Mean absolute error (PINN vs FDM): {metrics['pinn_vs_fdm']['mean_abs']:.6e}",
        f"Final total loss: {history['total'][-1]:.6e}",
    ]

    with open(outdir / "report_numbers.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))


def run_full_evaluation(
    model: nn.Module,
    cfg: Config,
    case: WaveCase,
    fdm: Dict[str, np.ndarray | float | int],
    history: Dict[str, List[float]],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    outdir = ensure_dir(cfg.outdir)
    figures_dir = ensure_dir(outdir / "figures")
    arrays_dir = ensure_dir(outdir / "arrays")

    x = np.asarray(fdm["x"])
    t = np.asarray(fdm["t"])
    U_fdm = np.asarray(fdm["U"])
    U_exact = np.asarray(fdm["U_exact"])
    U_pinn = predict_on_grid(model, x, t, device=device)

    abs_err_pinn_vs_exact = np.abs(U_pinn - U_exact)

    metrics = {
        "fdm_vs_exact": compute_metrics(U_fdm, U_exact),
        "pinn_vs_exact": compute_metrics(U_pinn, U_exact),
        "pinn_vs_fdm": compute_metrics(U_pinn, U_fdm),
    }

    print(f"Relative L2 error (FDM vs exact) : {metrics['fdm_vs_exact']['rel_l2']:.6e}")
    print(f"Relative L2 error (PINN vs exact): {metrics['pinn_vs_exact']['rel_l2']:.6e}")
    print(f"Relative L2 error (PINN vs FDM)  : {metrics['pinn_vs_fdm']['rel_l2']:.6e}")

    np.savez(
        arrays_dir / "wave_pinn_arrays.npz",
        x=x,
        t=t,
        U_exact=U_exact,
        U_fdm=U_fdm,
        U_pinn=U_pinn,
        abs_err_pinn_vs_exact=abs_err_pinn_vs_exact,
    )

    save_heatmap(U_exact, x, t, "Exact solution", r"$u(x,t)$", figures_dir / "exact_solution.png")
    save_heatmap(U_fdm, x, t, "FDM reference solution", r"$u(x,t)$", figures_dir / "fdm_solution.png")
    save_heatmap(U_pinn, x, t, "PINN prediction", r"$u(x,t)$", figures_dir / "pinn_solution.png")
    save_heatmap(
        abs_err_pinn_vs_exact,
        x,
        t,
        "Absolute error vs exact",
        r"$|u_{\mathrm{PINN}}-u_{\mathrm{exact}}|$",
        figures_dir / "abs_error_pinn_vs_exact.png",
    )
    save_comparison_slices(
        x,
        t,
        U_exact,
        U_fdm,
        U_pinn,
        cfg.slice_times,
        figures_dir / "comparison_slices.png",
    )
    save_loss_history(history, figures_dir / "loss_history.png")

    write_summary(cfg, case, fdm, history, metrics, device, outdir)
    return metrics
