from __future__ import annotations

import torch

from src.evaluate import run_full_evaluation
from src.fdm_solver import solve_wave_fdm
from src.pinn_model import MLP
from src.train_pinn import train_pinn
from src.utils import Config, WaveCase, ensure_dir, set_seed


def run_case(cfg: Config, case: WaveCase) -> None:
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outdir = ensure_dir(cfg.outdir)
    model_dir = ensure_dir(outdir / "model")

    print("=" * 70)
    print(f"Wave-equation PINN experiment: {case.name}")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Output directory: {outdir}")

    print("\n[1/4] Solving the FDM benchmark...")
    fdm = solve_wave_fdm(cfg, case)
    print(
        f"FDM done. nx={cfg.nx}, nt={fdm['nt']}, dx={fdm['dx']:.4e}, "
        f"dt={fdm['dt']:.4e}, CFL={fdm['cfl']:.4f}"
    )

    print("\n[2/4] Building and training the PINN...")
    model = MLP(in_dim=2, out_dim=1, hidden_layers=cfg.hidden_layers, width=cfg.width).to(device)
    history = train_pinn(model, cfg, case, fdm, device)
    torch.save(model.state_dict(), model_dir / "wave_pinn_model.pt")

    print("\n[3/4] Evaluating the PINN on the full grid...")
    run_full_evaluation(model, cfg, case, fdm, history, device)

    print("\nDone.")
    print(f"Main figures: {outdir / 'figures'}")
    print(f"Summary text: {outdir / 'report_numbers.txt'}")
    print(f"Summary JSON: {outdir / 'summary.json'}")
