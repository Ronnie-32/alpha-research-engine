from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_engine.config import ExperimentConfig
from alpha_engine.data.market_data import MarketDataset
from alpha_engine.portfolio.covariance import estimate_ledoit_wolf_cov, estimate_rolling_betas
from alpha_engine.portfolio.optimizers import (
    convex_qp_portfolio_weights,
    decile_long_short_weights,
    hrp_long_short_weights,
    vol_scaled_long_short_weights,
)


@dataclass(frozen=True)
class BacktestResult:
    strategy_name: str
    gross_returns: pd.Series
    net_returns: pd.Series
    turnover_one_way: pd.Series
    tc_drag: pd.Series
    weights_history: pd.DataFrame
    traded_delta_w: pd.DataFrame
    gross_leverage: pd.Series
    net_exposure: pd.Series
    cov_diagnostics: pd.DataFrame


def _compute_tc_cost(
    delta_w: pd.Series,
    asset_vol_daily: pd.Series,
    adv_dollar: pd.Series,
    linear_tc_bps: float,
    impact_coeff: float,
) -> float:
    # 双边交易成本 = 线性滑点佣金 + Barra/Almgren-Chriss 风格平方根市场冲击成本近似
    abs_dw = delta_w.abs()
    total_traded = float(abs_dw.sum())
    if total_traded <= 1e-12:
        return 0.0

    linear_cost = (linear_tc_bps / 1e4) * total_traded

    vol = asset_vol_daily.reindex(delta_w.index).fillna(float(asset_vol_daily.median())).clip(lower=1e-4)
    adv = adv_dollar.reindex(delta_w.index).fillna(float(adv_dollar.median())).clip(lower=1e6)
    rel_illiq = (float(adv.median()) / adv).clip(lower=0.25, upper=4.0)
    impact_cost = float(impact_coeff * np.sum(vol * np.sqrt(rel_illiq) * (abs_dw ** 1.5)))
    return linear_cost + impact_cost


def run_portfolio_backtest(
    signal_panel: pd.DataFrame,
    dataset: MarketDataset,
    config: ExperimentConfig,
    method: str,
    strategy_name: str,
    linear_tc_bps: float | None = None,
    impact_coeff: float | None = None,
    rebalance_freq: int | None = None,
) -> BacktestResult:
    # 严格 t -> t+1 执行协议：t 日收盘信号与历史数据生成目标权重，在 t+1 交易日实现收益
    tc_bps = config.portfolio.default_tc_bps if linear_tc_bps is None else linear_tc_bps
    imp_coeff = config.portfolio.default_impact_coeff if impact_coeff is None else impact_coeff
    reb_step = config.models.rebalance_frequency_days if rebalance_freq is None else rebalance_freq

    returns = dataset.returns
    spy_ret = dataset.macro["spy_ret"]
    sectors = dataset.sectors
    dollar_vol = dataset.dollar_volume

    signal_dates = signal_panel.index.intersection(returns.index).sort_values()
    if len(signal_dates) < 60:
        raise RuntimeError(f"策略 {strategy_name} 有效信号日期过少: {len(signal_dates)}")

    all_dates = returns.index
    tickers = list(returns.columns)

    vol_21d = returns.rolling(21, min_periods=15).std()
    adv_21d = dollar_vol.rolling(21, min_periods=15).mean()

    rebalance_set = set(signal_dates[::reb_step])

    current_w = pd.Series(0.0, index=tickers)
    gross_ret_list: list[tuple[pd.Timestamp, float]] = []
    net_ret_list: list[tuple[pd.Timestamp, float]] = []
    turnover_list: list[tuple[pd.Timestamp, float]] = []
    tc_list: list[tuple[pd.Timestamp, float]] = []
    lev_list: list[tuple[pd.Timestamp, float]] = []
    net_exp_list: list[tuple[pd.Timestamp, float]] = []
    weight_rows: list[tuple[pd.Timestamp, pd.Series]] = []
    traded_rows: list[tuple[pd.Timestamp, pd.Series]] = []
    cov_diag_rows: list[dict[str, float | str]] = []

    cov_window = config.portfolio.cov_window_days
    beta_window = config.portfolio.beta_window_days
    rebalances_per_year = 252.0 / float(max(1, reb_step))
    zero_series = pd.Series(0.0, index=tickers)

    for idx_pos, decision_dt in enumerate(signal_dates[:-1]):
        next_dt_pos = int(all_dates.get_loc(decision_dt)) + 1
        if next_dt_pos >= len(all_dates):
            break
        exec_dt = all_dates[next_dt_pos]

        # 决定当日是否调仓
        if decision_dt in rebalance_set or idx_pos == 0:
            sig_t = signal_panel.loc[decision_dt].reindex(tickers)
            loc_t = int(all_dates.get_loc(decision_dt))
            hist_start = max(0, loc_t - cov_window + 1)
            hist_ret_cov = returns.iloc[hist_start : loc_t + 1]
            hist_beta_start = max(0, loc_t - beta_window + 1)
            hist_ret_beta = returns.iloc[hist_beta_start : loc_t + 1]
            hist_mkt_beta = spy_ret.iloc[hist_beta_start : loc_t + 1]

            vol_t = vol_21d.loc[decision_dt].reindex(tickers)
            adv_t = adv_21d.loc[decision_dt].reindex(tickers)

            if method == "decile_ls":
                target_w = decile_long_short_weights(
                    signal=sig_t,
                    target_gross_leverage=config.portfolio.target_gross_leverage,
                    quantile=0.20,
                    max_single_weight=config.portfolio.max_single_weight * 2.0,
                )
            elif method == "vol_scaled_ls":
                target_w = vol_scaled_long_short_weights(
                    signal=sig_t,
                    asset_vol=vol_t,
                    sectors=sectors,
                    target_gross_leverage=config.portfolio.target_gross_leverage,
                    max_single_weight=config.portfolio.max_single_weight * 1.25,
                )
            elif method == "hrp_ls":
                cov_est = estimate_ledoit_wolf_cov(hist_ret_cov, annualize=False)
                cov_diag_rows.append(
                    {
                        "date": decision_dt.strftime("%Y-%m-%d"),
                        "shrinkage": cov_est.shrinkage,
                        "cond_sample": cov_est.cond_sample,
                        "cond_lw": cov_est.cond_lw,
                    }
                )
                target_w = hrp_long_short_weights(
                    signal=sig_t,
                    cov_matrix=cov_est.cov_lw,
                    cov_tickers=cov_est.tickers,
                    target_gross_leverage=config.portfolio.target_gross_leverage,
                    max_single_weight=config.portfolio.max_single_weight * 1.25,
                )
            elif method == "convex_qp":
                cov_est = estimate_ledoit_wolf_cov(hist_ret_cov, annualize=False)
                cov_diag_rows.append(
                    {
                        "date": decision_dt.strftime("%Y-%m-%d"),
                        "shrinkage": cov_est.shrinkage,
                        "cond_sample": cov_est.cond_sample,
                        "cond_lw": cov_est.cond_lw,
                    }
                )
                betas_t = estimate_rolling_betas(hist_ret_beta, hist_mkt_beta)
                target_w = convex_qp_portfolio_weights(
                    signal=sig_t,
                    cov_lw=cov_est.cov_lw,
                    cov_tickers=cov_est.tickers,
                    betas=betas_t,
                    sectors=sectors,
                    prev_weights=current_w,
                    adv_dollar=adv_t,
                    asset_vol_daily=vol_t,
                    target_gross_leverage=config.portfolio.target_gross_leverage,
                    max_single_weight=config.portfolio.max_single_weight,
                    max_sector_net_exposure=config.portfolio.max_sector_net_exposure,
                    max_beta_exposure=config.portfolio.max_beta_exposure,
                    risk_aversion=config.portfolio.risk_aversion,
                    turnover_penalty_bps=config.portfolio.turnover_penalty_bps,
                    impact_penalty_coeff=config.portfolio.impact_penalty_coeff,
                    rebalances_per_year=rebalances_per_year,
                )
            else:
                raise ValueError(f"未知的组合构建方法: {method}")

            delta_w = target_w - current_w
            one_way_to = 0.5 * float(delta_w.abs().sum())
            tc_cost = _compute_tc_cost(
                delta_w=delta_w,
                asset_vol_daily=vol_t,
                adv_dollar=adv_t,
                linear_tc_bps=tc_bps,
                impact_coeff=imp_coeff,
            )
            active_w = target_w
            traded_dw = delta_w.copy()
        else:
            one_way_to = 0.0
            tc_cost = 0.0
            active_w = current_w
            traded_dw = zero_series

        # 次日收益归因与持仓自然漂移更新
        r_next = returns.loc[exec_dt].reindex(tickers).fillna(0.0)
        port_gross = float(np.dot(active_w.to_numpy(dtype=float), r_next.to_numpy(dtype=float)))
        port_net = port_gross - tc_cost

        gross_ret_list.append((exec_dt, port_gross))
        net_ret_list.append((exec_dt, port_net))
        turnover_list.append((exec_dt, one_way_to))
        tc_list.append((exec_dt, tc_cost))
        lev_list.append((exec_dt, float(active_w.abs().sum())))
        net_exp_list.append((exec_dt, float(active_w.sum())))
        weight_rows.append((exec_dt, active_w.copy()))
        traded_rows.append((exec_dt, traded_dw))

        # 市场中性自融资组合持仓次日收盘漂移
        denom = max(1.0 + port_gross, 0.1)
        current_w = active_w * (1.0 + r_next) / denom

    gross_series = pd.Series(dict(gross_ret_list), name=f"{strategy_name}_gross")
    net_series = pd.Series(dict(net_ret_list), name=f"{strategy_name}_net")
    turnover_series = pd.Series(dict(turnover_list), name=f"{strategy_name}_turnover")
    tc_series = pd.Series(dict(tc_list), name=f"{strategy_name}_tc")
    lev_series = pd.Series(dict(lev_list), name=f"{strategy_name}_leverage")
    net_exp_series = pd.Series(dict(net_exp_list), name=f"{strategy_name}_net_exposure")
    weights_df = pd.DataFrame({dt: s for dt, s in weight_rows}).T
    weights_df.index.name = "date"
    traded_df = pd.DataFrame({dt: s for dt, s in traded_rows}).T
    traded_df.index.name = "date"
    cov_diag_df = pd.DataFrame(cov_diag_rows)

    return BacktestResult(
        strategy_name=strategy_name,
        gross_returns=gross_series,
        net_returns=net_series,
        turnover_one_way=turnover_series,
        tc_drag=tc_series,
        weights_history=weights_df,
        traded_delta_w=traded_df,
        gross_leverage=lev_series,
        net_exposure=net_exp_series,
        cov_diagnostics=cov_diag_df,
    )


def run_tc_sensitivity_sweep(
    backtest_results: dict[str, BacktestResult],
    dataset: MarketDataset,
    tc_bps_grid: list[float],
    impact_coeff: float,
) -> pd.DataFrame:
    # 严格基于调仓日真实交易变动量 traded_delta_w 核算不同线性滑点费率下的净绩效
    vol_21d = dataset.returns.rolling(21, min_periods=15).std().shift(1)
    adv_21d = dataset.dollar_volume.rolling(21, min_periods=15).mean().shift(1)
    rows: list[dict[str, float | str]] = []

    for name, res in backtest_results.items():
        dw_df = res.traded_delta_w
        abs_dw_sum = dw_df.abs().sum(axis=1)

        vol_al = vol_21d.reindex(dw_df.index)
        vol_med = vol_al.median(axis=1)
        vol_al = vol_al.T.fillna(vol_med).T.clip(lower=1e-4)

        adv_al = adv_21d.reindex(dw_df.index)
        adv_med = adv_al.median(axis=1)
        adv_al = adv_al.T.fillna(adv_med).T.clip(lower=1e6)

        rel_illiq = adv_al.rdiv(adv_med, axis=0).clip(lower=0.25, upper=4.0)
        impact_series = impact_coeff * (vol_al * np.sqrt(rel_illiq) * (dw_df.abs() ** 1.5)).sum(axis=1)

        for bps in tc_bps_grid:
            linear_series = (bps / 1e4) * abs_dw_sum
            net_ret = res.gross_returns - linear_series - impact_series
            ann_ret = float((1.0 + net_ret).prod() ** (252.0 / len(net_ret)) - 1.0)
            ann_vol = float(net_ret.std(ddof=1) * np.sqrt(252.0))
            sharpe = float((net_ret.mean() / net_ret.std(ddof=1)) * np.sqrt(252.0)) if net_ret.std(ddof=1) > 1e-12 else np.nan
            cum = (1.0 + net_ret).cumprod()
            max_dd = float((cum / cum.cummax() - 1.0).min())
            rows.append(
                {
                    "strategy": name,
                    "tc_bps": float(bps),
                    "net_cagr": ann_ret,
                    "net_vol": ann_vol,
                    "net_sharpe": sharpe,
                    "net_max_dd": max_dd,
                    "ann_turnover_one_way": float(res.turnover_one_way.mean() * 252.0),
                }
            )

    return pd.DataFrame(rows)
