from __future__ import annotations

from experiments.common import run_case
from src.utils import Config, build_case2_multi_mode


def main() -> None:
    cfg = Config(
        outdir="results/case2_multi_mode_tuned",
        hidden_layers=5,
        width=128,
        n_collocation=3000,
        n_boundary=400,
        n_initial=400,
        adam_epochs=5000,
        adam_lr=5e-4,
        slice_times=(0.25, 0.5, 0.75),
    )
    case = build_case2_multi_mode()
    case.name = "case2_multi_mode_tuned"
    run_case(cfg, case)


if __name__ == "__main__":
    main()
