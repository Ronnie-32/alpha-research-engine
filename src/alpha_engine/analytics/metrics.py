import numpy as np
import pandas as pd

from alpha_engine.portfolio.backtester import BacktestResult
from alpha_engine.validation.overfitting import (
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
)


def _cagr(returns: pd.Series, periods_per_year: int = 252) -> float:
    clean = returns.dropna()
    if clean.empty:
        return np.nan
    total = float((1.0 + clean).prod())
    if total <= 0.0:
        return -1.0
    return float(total ** (periods_per_year / len(clean)) - 1.0)


def _sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    clean = returns.dropna()
    if len(clean) < 5:
        return np.nan
    std = float(clean.std(ddof=1))
    if std <= 1e-12:
        return np.nan
    return float((clean.mean() / std) * np.sqrt(periods_per_year))


def _sortino(returns: pd.Series, periods_per_year: int = 252) -> float:
    clean = returns.dropna()
    downside = clean[clean < 0.0]
    if len(downside) < 5:
        return np.nan
    down_std = float(np.sqrt(np.mean(downside.to_numpy(dtype=float) ** 2)))
    if down_std <= 1e-12:
        return np.nan
    return float((clean.mean() / down_std) * np.sqrt(periods_per_year))


def _max_drawdown(returns: pd.Series) -> float:
    clean = returns.dropna()
    if clean.empty:
        return np.nan
    cum = (1.0 + clean).cumprod()
    dd = cum / cum.cummax() - 1.0
    return float(dd.min())


def compute_strategy_metrics(result: BacktestResult) -> dict[str, float | str]:
    net = result.net_returns.dropna()
    gross = result.gross_returns.dropna()

    net_cagr = _cagr(net)
    gross_cagr = _cagr(gross)
    net_vol = float(net.std(ddof=1) * np.sqrt(252.0))
    gross_vol = float(gross.std(ddof=1) * np.sqrt(252.0))
    net_sharpe = _sharpe(net)
    gross_sharpe = _sharpe(gross)
    net_sortino = _sortino(net)
    max_dd = _max_drawdown(net)
    calmar = float(net_cagr / abs(max_dd)) if np.isfinite(max_dd) and abs(max_dd) > 1e-12 else np.nan

    hit_rate = float((net > 0.0).mean())
    pos_sum = float(net[net > 0.0].sum())
    neg_sum = float(abs(net[net < 0.0].sum()))
    profit_factor = float(pos_sum / neg_sum) if neg_sum > 1e-12 else np.nan

    var_95 = float(np.quantile(net.to_numpy(dtype=float), 0.05))
    cvar_95 = float(net[net <= var_95].mean()) if np.any(net <= var_95) else var_95

    ann_turnover = float(result.turnover_one_way.mean() * 252.0)
    ann_tc_drag = float(result.tc_drag.mean() * 252.0)
    psr = probabilistic_sharpe_ratio(net, benchmark_sr_annual=0.0)
    min_trl = minimum_track_record_length(net, benchmark_sr_annual=0.0, confidence=0.95)

    return {
        "strategy": result.strategy_name,
        "gross_cagr": gross_cagr,
        "net_cagr": net_cagr,
        "gross_vol": gross_vol,
        "net_vol": net_vol,
        "gross_sharpe": gross_sharpe,
        "net_sharpe": net_sharpe,
        "net_sortino": net_sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "ann_turnover_one_way": ann_turnover,
        "ann_tc_drag": ann_tc_drag,
        "daily_hit_rate": hit_rate,
        "profit_factor": profit_factor,
        "daily_var_95": var_95,
        "daily_cvar_95": cvar_95,
        "avg_gross_leverage": float(result.gross_leverage.mean()),
        "avg_net_exposure": float(result.net_exposure.mean()),
        "psr_vs_zero": psr,
        "min_trl_days": min_trl,
        "n_days": float(len(net)),
    }


def summarize_backtest_results(results: dict[str, BacktestResult]) -> pd.DataFrame:
    rows = [compute_strategy_metrics(res) for res in results.values()]
    return pd.DataFrame(rows).sort_values("net_sharpe", ascending=False).reset_index(drop=True)
