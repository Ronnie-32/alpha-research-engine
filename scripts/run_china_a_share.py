import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alpha_engine.config import load_config
from alpha_engine.data.china_a_share import load_china_a_share_dataset
from alpha_engine.factors.diagnostics import evaluate_factor_panel
from alpha_engine.factors.library import compute_raw_factors
from alpha_engine.factors.preprocess import preprocess_factor_panel
from alpha_engine.models.alpha_models import run_walk_forward_models
from alpha_engine.models.evaluation import evaluate_model_predictions
from alpha_engine.portfolio.a_share_rules import run_a_share_enhanced_backtest

MM_TO_INCH = 1.0 / 25.4


def _perf_summary(ret: pd.Series, bench: pd.Series, turnover: pd.Series) -> dict[str, float]:
    excess = ret - bench
    cagr = float((1.0 + ret).prod() ** (252.0 / len(ret)) - 1.0)
    bench_cagr = float((1.0 + bench).prod() ** (252.0 / len(bench)) - 1.0)
    excess_ann = float(excess.mean() * 252.0)
    te = float(excess.std(ddof=1) * np.sqrt(252.0))
    ir = float(excess_ann / te) if te > 1e-12 else np.nan
    vol = float(ret.std(ddof=1) * np.sqrt(252.0))
    sharpe = float((ret.mean() / ret.std(ddof=1)) * np.sqrt(252.0)) if ret.std(ddof=1) > 1e-12 else np.nan
    cum_exc = (1.0 + excess).cumprod()
    exc_dd = float((cum_exc / cum_exc.cummax() - 1.0).min())
    cum_nav = (1.0 + ret).cumprod()
    max_dd = float((cum_nav / cum_nav.cummax() - 1.0).min())
    return {
        "net_cagr": cagr,
        "bench_cagr": bench_cagr,
        "excess_ann_ret": excess_ann,
        "tracking_error": te,
        "information_ratio": ir,
        "net_vol": vol,
        "net_sharpe": sharpe,
        "max_drawdown": max_dd,
        "excess_max_dd": exc_dd,
        "ann_turnover_one_way": float(turnover.mean() * 252.0),
    }


def _plot_us_vs_cn_comparison(
    us_factors: pd.DataFrame,
    cn_factors: pd.DataFrame,
    cn_bt_map: dict[str, object],
    figures_dir: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )

    merged = (
        us_factors[["factor", "category", "icir"]]
        .rename(columns={"icir": "us_icir"})
        .merge(
            cn_factors[["factor", "icir"]].rename(columns={"icir": "cn_icir"}),
            on="factor",
            how="inner",
        )
        .sort_values("cn_icir", ascending=True)
        .reset_index(drop=True)
    )

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(180.0 * MM_TO_INCH, 90.0 * MM_TO_INCH),
        gridspec_kw={"width_ratios": [1.1, 1.15], "wspace": 0.36},
    )

    # Panel a: 中美 24 因子 ICIR 哑铃对比图
    y = np.arange(len(merged))
    ax_a.hlines(y, merged["us_icir"], merged["cn_icir"], color="#BDC3C7", linewidth=1.0, zorder=1)
    ax_a.scatter(merged["us_icir"], y, color="#3B6FB6", s=24, label="US S&P 500 (88 stocks)", zorder=3)
    ax_a.scatter(merged["cn_icir"], y, color="#C8524C", s=24, marker="D", label="China CSI 300 (56 stocks)", zorder=3)
    ax_a.axvline(0.0, color="#222222", linewidth=0.7, linestyle="--")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(merged["factor"], fontsize=6.0)
    ax_a.set_xlabel("Cross-sectional rank ICIR (10-day forward horizon)")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(axis="x", linestyle="--", linewidth=0.45, alpha=0.35)
    ax_a.legend(frameon=False, loc="lower right", fontsize=6.6)
    ax_a.text(-0.40, 1.04, "a", transform=ax_a.transAxes, fontsize=10.0, fontweight="bold", va="top")

    # Panel b: 中国 A 股指数增强组合累计超额收益曲线（扣 T+1、涨跌停拦截与印花税）
    styles = {
        "CSI300_Enhanced_Ensemble": ("#1B4F72", "-", 1.5, "Enhanced ML Ensemble (Net Excess)"),
        "CSI300_Enhanced_ElasticNet": ("#2E8B7A", "--", 1.2, "Enhanced ElasticNet (Net Excess)"),
        "CSI300_Enhanced_EqualWeight": ("#7F8C8D", ":", 1.1, "Enhanced EqualWeight (Net Excess)"),
    }
    for key, (col, ls, lw, lbl) in styles.items():
        if key not in cn_bt_map:
            continue
        res = cn_bt_map[key]
        cum_exc = (1.0 + res.excess_returns).cumprod()
        ir = float((res.excess_returns.mean() / res.excess_returns.std(ddof=1)) * np.sqrt(252.0))
        ax_b.plot(cum_exc.index, cum_exc.values, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (IR={ir:.2f})")

    ax_b.axhline(1.0, color="#222222", linewidth=0.6, linestyle="--")
    ax_b.set_ylabel("Cumulative net excess wealth vs. 510300.SS")
    ax_b.set_xlabel("Out-of-sample trading date (China A-share)")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.35)
    ax_b.legend(frameon=False, loc="upper left", fontsize=6.8)
    ax_b.text(-0.14, 1.04, "b", transform=ax_b.transAxes, fontsize=10.0, fontweight="bold", va="top")

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "fig7_us_vs_cn_comparison.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(figures_dir / "fig7_us_vs_cn_comparison.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config(Path("configs/experiment_config.yaml"))
    tables_dir = cfg.outputs.tables_dir
    figures_dir = cfg.outputs.figures_dir
    tables_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] 加载中国 A 股沪深 300 核心行业代表股与 510300.SS 基准...", flush=True)
    cn_ds = load_china_a_share_dataset(
        start_date="2016-01-01",
        end_date=cfg.data.end_date,
        cache_dir=cfg.data.cache_dir,
    )
    print(
        f"    A 股有效标的: {len(cn_ds.tickers)} | 交易日: {len(cn_ds.dates)} "
        f"({cn_ds.dates.min().strftime('%Y-%m-%d')} 至 {cn_ds.dates.max().strftime('%Y-%m-%d')})",
        flush=True,
    )

    print("[2/4] 计算 A 股 24 因子截面诊断并与美股 S&P 500 同口径对比...", flush=True)
    raw_cn = compute_raw_factors(cn_ds)
    proc_cn = preprocess_factor_panel(
        raw_cn,
        sectors=cn_ds.sectors,
        mad_multiplier=cfg.factors.winsor_mad_multiplier,
        neutralize_sector=True,
    )
    cn_factor_summary, _, _ = evaluate_factor_panel(
        processed_factors=proc_cn,
        close=cn_ds.close,
        primary_horizon=cfg.factors.forward_horizon_days,
        decay_horizons=cfg.factors.decay_horizons,
        newey_west_lags=cfg.factors.newey_west_lags,
    )
    cn_factor_summary.to_csv(tables_dir / "cn_factor_diagnostics.csv", index=False)

    us_factor_summary = pd.read_csv(tables_dir / "factor_diagnostics.csv")
    us_cn_compare = (
        us_factor_summary[["factor", "category", "mean_rank_ic", "icir", "ic_nw_tstat"]]
        .rename(
            columns={
                "mean_rank_ic": "us_mean_ic",
                "icir": "us_icir",
                "ic_nw_tstat": "us_nw_tstat",
            }
        )
        .merge(
            cn_factor_summary[["factor", "mean_rank_ic", "icir", "ic_nw_tstat"]].rename(
                columns={
                    "mean_rank_ic": "cn_mean_ic",
                    "icir": "cn_icir",
                    "ic_nw_tstat": "cn_nw_tstat",
                }
            ),
            on="factor",
            how="inner",
        )
    )
    us_cn_compare["icir_diff_cn_minus_us"] = us_cn_compare["cn_icir"] - us_cn_compare["us_icir"]
    us_cn_compare.to_csv(tables_dir / "us_vs_cn_factor_comparison.csv", index=False)

    print("[3/4] 运行中国 A 股 Walk-Forward 样本外预测与制度摩擦增强回测...", flush=True)
    wf_cn = run_walk_forward_models(proc_cn, cn_ds, cfg)
    cn_model_summary, _ = evaluate_model_predictions(
        wf_cn.predictions, wf_cn.target_panel, newey_west_lags=cfg.factors.newey_west_lags
    )
    cn_model_summary.to_csv(tables_dir / "cn_model_comparison.csv", index=False)

    bt_specs = [
        ("CSI300_Enhanced_Ensemble", wf_cn.predictions["Ensemble"]),
        ("CSI300_Enhanced_ElasticNet", wf_cn.predictions["ElasticNet"]),
        ("CSI300_Enhanced_Ridge", wf_cn.predictions["Ridge"]),
        ("CSI300_Enhanced_EqualWeight", wf_cn.predictions["EqualWeight"]),
    ]
    cn_bt_map = {}
    perf_rows = []
    for name, sig in bt_specs:
        res = run_a_share_enhanced_backtest(
            signal_panel=sig,
            dataset=cn_ds,
            strategy_name=name,
            rebalance_freq=cfg.models.rebalance_frequency_days,
            buy_fee_bps=5.0,
            sell_fee_bps=5.0,
            stamp_duty_bps=5.0,
            tilt_strength=0.75,
            max_single_weight=0.06,
        )
        cn_bt_map[name] = res
        stats_row = _perf_summary(res.net_returns, res.benchmark_returns, res.turnover_one_way)
        stats_row["strategy"] = name
        stats_row["limit_up_blocked"] = res.limit_up_blocked
        stats_row["limit_down_blocked"] = res.limit_down_blocked
        perf_rows.append(stats_row)

    cn_perf_df = pd.DataFrame(perf_rows).sort_values("information_ratio", ascending=False).reset_index(drop=True)
    cn_perf_df.to_csv(tables_dir / "cn_strategy_performance.csv", index=False)

    print("[4/4] 导出中美对比图表 fig7_us_vs_cn_comparison 与汇总 JSON...", flush=True)
    _plot_us_vs_cn_comparison(us_factor_summary, cn_factor_summary, cn_bt_map, figures_dir)

    cn_summary = {
        "dataset": {
            "n_tickers": len(cn_ds.tickers),
            "n_trading_days": len(cn_ds.dates),
            "start_date": cn_ds.dates.min().strftime("%Y-%m-%d"),
            "end_date": cn_ds.dates.max().strftime("%Y-%m-%d"),
            "oos_start_date": cn_bt_map["CSI300_Enhanced_Ensemble"].net_returns.index.min().strftime("%Y-%m-%d"),
            "oos_end_date": cn_bt_map["CSI300_Enhanced_Ensemble"].net_returns.index.max().strftime("%Y-%m-%d"),
            "oos_trading_days": int(len(cn_bt_map["CSI300_Enhanced_Ensemble"].net_returns)),
        },
        "top_cn_factors": cn_factor_summary.head(5).to_dict(orient="records"),
        "cn_model_comparison": cn_model_summary.to_dict(orient="records"),
        "cn_strategy_performance": cn_perf_df.to_dict(orient="records"),
    }
    with (tables_dir / "cn_experiment_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(cn_summary, handle, ensure_ascii=False, indent=2)

    print("\n=== 中国 A 股沪深 300 增强回测摘要（含 T+1、涨跌停过滤与卖出 5 bps 印花税）===")
    for _, r in cn_perf_df.iterrows():
        print(
            f"{r['strategy']:30s} | Net CAGR={r['net_cagr']*100:6.2f}% | "
            f"Excess={r['excess_ann_ret']*100:6.2f}% | IR={r['information_ratio']:5.2f} | "
            f"1W-TO={r['ann_turnover_one_way']:5.2f}x | LimitBlocked=({int(r['limit_up_blocked'])}/{int(r['limit_down_blocked'])})"
        )


if __name__ == "__main__":
    main()
