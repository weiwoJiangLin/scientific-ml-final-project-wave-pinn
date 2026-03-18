"""Entry point for the multi-mode experiment."""

from __future__ import annotations

from experiments.common import run_case
from src.utils import Config, build_case2_multi_mode


def main() -> None:
    cfg = Config(outdir="results/case2_multi_mode")
    case = build_case2_multi_mode()
    run_case(cfg, case)


if __name__ == "__main__":
    main()
