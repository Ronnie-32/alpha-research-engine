import json
from typing import Any

import numpy as np
import pandas as pd

from alpha_engine.analytics.attribution import (
    compute_sector_exposure_audit,
    run_ff6_attribution,
)
from alpha_engine.analytics.metrics import summarize_backtest_results
from alpha_engine.analytics.regimes import evaluate_calendar_periods, evaluate_vix_regimes
from alpha_engine.config import ExperimentConfig
from alpha_engine.data.fama_french import load_fama_french_factors
from alpha_engine.data.market_data import load_market_dataset
from alpha_engine.factors.diagnostics import evaluate_factor_panel
from alpha_engine.factors.library import compute_raw_factors
from alpha_engine.factors.preprocess import preprocess_factor_panel
from alpha_engine.models.alpha_models import run_walk_forward_models
from alpha_engine.models.evaluation import evaluate_model_predictions
from alpha_engine.portfolio.backtester import (
    BacktestResult,
    run_portfolio_backtest,
    run_tc_sensitivity_sweep,
)
from alpha_engine.validation.overfitting import compute_cscv_pbo, deflated_sharpe_ratio
from alpha_engine.visualization.figures import generate_all_figures


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    return obj


def run_full_pipeline(config: ExperimentConfig, force_refresh_data: bool = False) -> dict[str, Any]:
    tables_dir = config.outputs.tables_dir
    figures_dir = config.outputs.figures_dir
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("[1/7] 加载真实美股市场行情与 Kenneth French 日频因子数据...")
    dataset = load_market_dataset(
        start_date=config.data.start_date,
        end_date=config.data.end_date,
        cache_dir=config.data.cache_dir,
        min_history_days=config.data.min_history_days,
        max_missing_ratio=config.data.max_missing_ratio,
        force_refresh=force_refresh_data,
    )
    ff_factors = load_fama_french_factors(
        cache_dir=config.data.cache_dir,
        force_refresh=force_refresh_data,
    )
    print(
        f"    标的数: {len(dataset.tickers)} | 交易日: {len(dataset.dates)} "
        f"({dataset.dates.min().strftime('%Y-%m-%d')} 至 {dataset.dates.max().strftime('%Y-%m-%d')})"
    )

    print("[2/7] 计算 24 个跨维度 Alpha 因子并执行截面标准化与行业中性化...")
    raw_factors = compute_raw_factors(dataset)
    processed_factors = preprocess_factor_panel(
        raw_factors=raw_factors,
        sectors=dataset.sectors,
        mad_multiplier=config.factors.winsor_mad_multiplier,
        neutralize_sector=config.factors.neutralize_sector,
    )

    factor_summary, factor_decay, factor_corr = evaluate_factor_panel(
        processed_factors=processed_factors,
        close=dataset.close,
        primary_horizon=config.factors.forward_horizon_days,
        decay_horizons=config.factors.decay_horizons,
        newey_west_lags=config.factors.newey_west_lags,
    )
    factor_summary.to_csv(tables_dir / "factor_diagnostics.csv", index=False)
    factor_decay.to_csv(tables_dir / "factor_ic_decay.csv", index=False)
    factor_corr.to_csv(tables_dir / "factor_correlation_matrix.csv")

    print("[3/7] 运行严格零泄露 Walk-Forward 机器学习模型竞赛 (7 类模型 + PurgedKFold)...")
    wf_result = run_walk_forward_models(
        processed_factors=processed_factors,
        dataset=dataset,
        config=config,
    )
    model_summary, ic_series_map = evaluate_model_predictions(
        predictions=wf_result.predictions,
        target_panel=wf_result.target_panel,
        newey_west_lags=config.factors.newey_west_lags,
    )
    model_summary.to_csv(tables_dir / "model_comparison.csv", index=False)
    wf_result.feature_importance.to_csv(tables_dir / "feature_importance.csv", index=False)
    wf_result.selected_hyperparams.to_csv(tables_dir / "walk_forward_hyperparams.csv", index=False)

    print("[4/7] 运行组合构建与交易成本感知凸优化回测...")
    ensemble_sig = wf_result.predictions["Ensemble"]
    eq_sig = wf_result.predictions["EqualWeight"]

    primary_specs: list[tuple[str, pd.DataFrame, str]] = [
        ("Convex_QP_Ensemble", ensemble_sig, "convex_qp"),
        ("HRP_Ensemble", ensemble_sig, "hrp_ls"),
        ("VolScaled_Ensemble", ensemble_sig, "vol_scaled_ls"),
        ("Decile_Ensemble", ensemble_sig, "decile_ls"),
        ("Decile_EqualWeight", eq_sig, "decile_ls"),
    ]
    primary_results: dict[str, BacktestResult] = {}
    for strat_name, sig_df, method_name in primary_specs:
        print(f"    回测主策略: {strat_name} ({method_name})")
        primary_results[strat_name] = run_portfolio_backtest(
            signal_panel=sig_df,
            dataset=dataset,
            config=config,
            method=method_name,
            strategy_name=strat_name,
        )

    strategy_summary = summarize_backtest_results(primary_results)
    strategy_summary.to_csv(tables_dir / "strategy_performance.csv", index=False)

    # 导出净收益与协方差条件数诊断明细
    net_returns_df = pd.DataFrame({k: v.net_returns for k, v in primary_results.items()})
    net_returns_df["SPY_Benchmark"] = dataset.macro["spy_ret"].reindex(net_returns_df.index)
    net_returns_df.to_csv(tables_dir / "strategy_net_returns.csv")

    cov_diag_df = primary_results["Convex_QP_Ensemble"].cov_diagnostics
    cov_diag_df.to_csv(tables_dir / "covariance_diagnostics.csv", index=False)

    print("[5/7] 运行真实候选试验池多重检验审计 (CSCV-PBO & Deflated Sharpe Ratio)...")
    trial_results: dict[str, BacktestResult] = dict(primary_results)
    for model_name in ["Ridge", "ElasticNet", "Huber", "LightGBM", "MLP_NN"]:
        for method_key, suffix in [("vol_scaled_ls", "VolScaled"), ("decile_ls", "Decile")]:
            t_name = f"{suffix}_{model_name}"
            trial_results[t_name] = run_portfolio_backtest(
                signal_panel=wf_result.predictions[model_name],
                dataset=dataset,
                config=config,
                method=method_key,
                strategy_name=t_name,
            )

    trials_ret_df = pd.DataFrame({name: res.net_returns for name, res in trial_results.items()}).dropna()
    pbo_result = compute_cscv_pbo(trials_ret_df, n_subperiods=12)

    trial_sharpes = [
        float((trials_ret_df[col].mean() / trials_ret_df[col].std(ddof=1)) * np.sqrt(252.0))
        for col in trials_ret_df.columns
    ]
    dsr_rows: list[dict[str, float | str]] = []
    for col, sr_ann in zip(trials_ret_df.columns, trial_sharpes):
        dsr_info = deflated_sharpe_ratio(
            returns=trials_ret_df[col],
            trial_sharpe_ratios_annual=trial_sharpes,
            n_effective_trials=len(trial_sharpes),
        )
        dsr_rows.append(
            {
                "trial_name": col,
                "net_sharpe": sr_ann,
                "sr_zero_annual": dsr_info["sr_zero_annual"],
                "dsr": dsr_info["dsr"],
                "n_trials": dsr_info["n_trials"],
            }
        )
    dsr_df = pd.DataFrame(dsr_rows).sort_values("net_sharpe", ascending=False).reset_index(drop=True)
    dsr_df.to_csv(tables_dir / "overfitting_dsr_audit.csv", index=False)

    print("[6/7] 运行交易成本敏感性、Fama-French 6 因子归因与市场状态压力测试...")
    tc_sensitivity = run_tc_sensitivity_sweep(
        backtest_results=primary_results,
        dataset=dataset,
        tc_bps_grid=config.portfolio.tc_sensitivity_bps,
        impact_coeff=config.portfolio.default_impact_coeff,
    )
    tc_sensitivity.to_csv(tables_dir / "tc_sensitivity.csv", index=False)

    ff6_table = run_ff6_attribution(
        results=primary_results,
        ff_factors=ff_factors,
        newey_west_lags=config.factors.newey_west_lags,
    )
    ff6_table.to_csv(tables_dir / "ff6_attribution.csv", index=False)

    exposure_audit = compute_sector_exposure_audit(
        results=primary_results,
        sectors=dataset.sectors,
        spy_returns=dataset.macro["spy_ret"],
    )
    exposure_audit.to_csv(tables_dir / "exposure_audit.csv", index=False)

    vix_regimes = evaluate_vix_regimes(
        results=primary_results,
        vix_series=dataset.macro["vix"],
        spy_returns=dataset.macro["spy_ret"].reindex(net_returns_df.index),
    )
    vix_regimes.to_csv(tables_dir / "vix_regime_performance.csv", index=False)

    calendar_periods = evaluate_calendar_periods(
        results=primary_results,
        spy_returns=dataset.macro["spy_ret"].reindex(net_returns_df.index),
    )
    calendar_periods.to_csv(tables_dir / "calendar_period_performance.csv", index=False)

    print("[7/7] 渲染 6 套出版级多面板研究图表 (PDF + 300 DPI PNG)...")
    saved_figures = generate_all_figures(
        factor_summary=factor_summary,
        factor_corr=factor_corr,
        ic_series_map=ic_series_map,
        feature_importance=wf_result.feature_importance,
        backtest_results=primary_results,
        spy_returns=dataset.macro["spy_ret"],
        tc_sensitivity=tc_sensitivity,
        cov_diagnostics=cov_diag_df,
        ff6_table=ff6_table,
        vix_regime_table=vix_regimes,
        pbo_result=pbo_result,
        dsr_table=dsr_df,
        figures_dir=figures_dir,
        forward_horizon=config.factors.forward_horizon_days,
    )

    # 汇总关键实验结果写入 JSON 便于报告与文档自动引用
    summary_payload: dict[str, Any] = {
        "dataset": {
            "n_tickers": len(dataset.tickers),
            "n_trading_days": len(dataset.dates),
            "start_date": dataset.dates.min().strftime("%Y-%m-%d"),
            "end_date": dataset.dates.max().strftime("%Y-%m-%d"),
            "oos_start_date": net_returns_df.index.min().strftime("%Y-%m-%d"),
            "oos_end_date": net_returns_df.index.max().strftime("%Y-%m-%d"),
            "oos_trading_days": int(len(net_returns_df)),
            "n_retrains": len(wf_result.retrain_dates),
            "forward_horizon_days": int(config.factors.forward_horizon_days),
            "rebalance_frequency_days": int(config.models.rebalance_frequency_days),
        },
        "covariance_summary": {
            "median_cond_sample": float(cov_diag_df["cond_sample"].median()),
            "median_cond_lw": float(cov_diag_df["cond_lw"].median()),
            "max_cond_sample": float(cov_diag_df["cond_sample"].max()),
            "max_cond_lw": float(cov_diag_df["cond_lw"].max()),
            "mean_shrinkage": float(cov_diag_df["shrinkage"].mean()),
        },
        "overfitting_audit": {
            "n_trials": int(len(trial_sharpes)),
            "cscv_pbo": float(pbo_result["pbo"]),
            "cscv_prob_oos_loss": float(pbo_result["prob_oos_loss"]),
            "cscv_median_logit": float(pbo_result["median_logit"]),
            "cscv_n_combinations": int(pbo_result["n_combinations"]),
        },
        "top_factors": factor_summary.head(6).to_dict(orient="records"),
        "model_comparison": model_summary.to_dict(orient="records"),
        "strategy_performance": strategy_summary.to_dict(orient="records"),
        "ff6_attribution": ff6_table.to_dict(orient="records"),
        "exposure_audit": exposure_audit.to_dict(orient="records"),
        "dsr_top": dsr_df.head(6).to_dict(orient="records"),
        "saved_figures": [str(p.name) for p in saved_figures],
    }

    with (tables_dir / "experiment_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(_to_serializable(summary_payload), handle, ensure_ascii=False, indent=2)

    print("全流程实证实验与图表导出完成。")
    return summary_payload
