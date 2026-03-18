from __future__ import annotations

from experiments.common import run_case
from src.utils import Config, build_case1_single_mode


def main() -> None:
    cfg = Config(outdir="results/case1_single_mode")
    case = build_case1_single_mode()
    run_case(cfg, case)


if __name__ == "__main__":
    main()
