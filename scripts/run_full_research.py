import argparse
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from alpha_engine.config import load_config
from alpha_engine.pipeline import run_full_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end empirical quant alpha research pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to YAML experiment configuration file.",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Force redownload of Yahoo Finance and Kenneth French datasets.",
    )
    args = parser.parse_args()

    config = load_config(Path(args.config))
    summary = run_full_pipeline(config=config, force_refresh_data=args.refresh_data)

    print("\n=== 核心样本外策略绩效摘要 ===")
    for row in summary["strategy_performance"]:
        print(
            f"{row['strategy']:22s} | Net CAGR={row['net_cagr']*100:6.2f}% | "
            f"Vol={row['net_vol']*100:5.2f}% | Net SR={row['net_sharpe']:5.2f} | "
            f"MaxDD={row['max_drawdown']*100:6.2f}% | 1W-TO={row['ann_turnover_one_way']:5.2f}x"
        )
    print(
        f"\nCSCV-PBO ({summary['overfitting_audit']['n_trials']} trials, "
        f"{summary['overfitting_audit']['cscv_n_combinations']} splits): "
        f"{summary['overfitting_audit']['cscv_pbo']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
