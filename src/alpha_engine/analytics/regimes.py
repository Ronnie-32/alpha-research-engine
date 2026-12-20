import numpy as np
import pandas as pd

from alpha_engine.portfolio.backtester import BacktestResult


def _slice_stats(series: pd.Series) -> dict[str, float]:
    clean = series.dropna()
    if len(clean) < 10:
        return {"ann_ret": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "max_dd": np.nan, "n_days": float(len(clean))}
    ann_ret = float(clean.mean() * 252.0)
    ann_vol = float(clean.std(ddof=1) * np.sqrt(252.0))
    sharpe = float(ann_ret / ann_vol) if ann_vol > 1e-12 else np.nan
    cum = (1.0 + clean).cumprod()
    max_dd = float((cum / cum.cummax() - 1.0).min())
    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "n_days": float(len(clean)),
    }


def evaluate_vix_regimes(
    results: dict[str, BacktestResult],
    vix_series: pd.Series,
    spy_returns: pd.Series,
) -> pd.DataFrame:
    # 使用前一日 VIX 水平划分市场波动状态，避免日内前视信息
    vix_lag = vix_series.shift(1)
    regimes = pd.Series(index=vix_lag.index, dtype="object")
    regimes[vix_lag < 16.0] = "Low Vol (VIX < 16)"
    regimes[(vix_lag >= 16.0) & (vix_lag < 24.0)] = "Normal (16 <= VIX < 24)"
    regimes[vix_lag >= 24.0] = "Stress (VIX >= 24)"

    series_map: dict[str, pd.Series] = {name: res.net_returns for name, res in results.items()}
    series_map["SPY_Benchmark"] = spy_returns

    rows: list[dict[str, float | str]] = []
    for strat_name, ret_series in series_map.items():
        aligned = pd.concat([ret_series.rename("ret"), regimes.rename("regime")], axis=1).dropna()
        for regime_name in ["Low Vol (VIX < 16)", "Normal (16 <= VIX < 24)", "Stress (VIX >= 24)"]:
            sub = aligned.loc[aligned["regime"] == regime_name, "ret"]
            st = _slice_stats(sub)
            rows.append({"strategy": strat_name, "regime": regime_name, **st})
    return pd.DataFrame(rows)


def evaluate_calendar_periods(
    results: dict[str, BacktestResult],
    spy_returns: pd.Series,
) -> pd.DataFrame:
    periods = [
        ("2018-2019 Late Cycle", "2018-01-01", "2019-12-31"),
        ("2020 COVID Shock", "2020-01-01", "2020-12-31"),
        ("2021 Liquidity Expansion", "2021-01-01", "2021-12-31"),
        ("2022 Rate-Hike Bear", "2022-01-01", "2022-12-31"),
        ("2023-2026 AI Cycle", "2023-01-01", "2026-12-31"),
    ]
    series_map: dict[str, pd.Series] = {name: res.net_returns for name, res in results.items()}
    series_map["SPY_Benchmark"] = spy_returns

    rows: list[dict[str, float | str]] = []
    for strat_name, ret_series in series_map.items():
        for label, start_dt, end_dt in periods:
            sub = ret_series.loc[(ret_series.index >= start_dt) & (ret_series.index <= end_dt)]
            if len(sub) < 10:
                continue
            st = _slice_stats(sub)
            rows.append({"strategy": strat_name, "period": label, **st})
    return pd.DataFrame(rows)
