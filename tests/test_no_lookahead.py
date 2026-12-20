import numpy as np
import pandas as pd

from alpha_engine.data.market_data import MarketDataset
from alpha_engine.factors.library import compute_raw_factors
from alpha_engine.factors.preprocess import preprocess_factor_panel


def _build_synthetic_market(seed: int = 123, n_days: int = 340, n_assets: int = 24) -> MarketDataset:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    tickers = [f"STK_{i:02d}" for i in range(n_assets)]
    sectors = pd.Series({t: f"Sector_{i % 4}" for i, t in enumerate(tickers)}, name="sector")

    mkt_ret = rng.normal(0.0003, 0.011, size=n_days)
    betas = rng.uniform(0.7, 1.4, size=n_assets)
    idio = rng.normal(0.0, 0.015, size=(n_days, n_assets))
    rets = np.outer(mkt_ret, betas) + idio

    close_vals = 100.0 * np.cumprod(1.0 + rets, axis=0)
    open_vals = close_vals * (1.0 + rng.normal(0.0, 0.004, size=(n_days, n_assets)))
    high_vals = np.maximum(open_vals, close_vals) * (1.0 + rng.uniform(0.002, 0.018, size=(n_days, n_assets)))
    low_vals = np.minimum(open_vals, close_vals) * (1.0 - rng.uniform(0.002, 0.018, size=(n_days, n_assets)))
    vol_vals = rng.uniform(1e6, 8e6, size=(n_days, n_assets))

    open_df = pd.DataFrame(open_vals, index=dates, columns=tickers)
    high_df = pd.DataFrame(high_vals, index=dates, columns=tickers)
    low_df = pd.DataFrame(low_vals, index=dates, columns=tickers)
    close_df = pd.DataFrame(close_vals, index=dates, columns=tickers)
    vol_df = pd.DataFrame(vol_vals, index=dates, columns=tickers)
    dvol_df = close_df * vol_df
    ret_df = close_df.pct_change(fill_method=None)

    spy_px = 300.0 * np.cumprod(1.0 + mkt_ret)
    macro = pd.DataFrame(
        {
            "spy": spy_px,
            "vix": 18.0 + np.cumsum(rng.normal(0.0, 0.4, size=n_days)).clip(-6, 30),
            "tnx": 3.5 + rng.normal(0.0, 0.1, size=n_days),
            "irx": 2.5 + rng.normal(0.0, 0.05, size=n_days),
        },
        index=dates,
    )
    macro["spy_ret"] = macro["spy"].pct_change()
    macro["vix_chg_5d"] = macro["vix"].pct_change(5)
    macro["term_spread"] = macro["tnx"] - macro["irx"]

    return MarketDataset(
        open=open_df,
        high=high_df,
        low=low_df,
        close=close_df,
        volume=vol_df,
        dollar_volume=dvol_df,
        returns=ret_df,
        macro=macro,
        sectors=sectors,
    )


def test_zero_lookahead_tampering_audit() -> None:
    # 严格前视偏差篡改测试：剧烈修改 cutoff 之后的未来行情，断言 cutoff 及以前全部 24 个因子逐位不变
    ds_orig = _build_synthetic_market(seed=77)
    cutoff_pos = 290
    cutoff_date = ds_orig.dates[cutoff_pos]

    close_tampered = ds_orig.close.copy()
    open_tampered = ds_orig.open.copy()
    high_tampered = ds_orig.high.copy()
    low_tampered = ds_orig.low.copy()
    vol_tampered = ds_orig.volume.copy()
    macro_tampered = ds_orig.macro.copy()

    # 在 cutoff+1 之后施加极端未来价格与成交量扰动
    future_slice = ds_orig.dates[cutoff_pos + 1 :]
    close_tampered.loc[future_slice] *= 2.75
    open_tampered.loc[future_slice] *= 2.60
    high_tampered.loc[future_slice] *= 3.10
    low_tampered.loc[future_slice] *= 2.20
    vol_tampered.loc[future_slice] *= 9.50
    macro_tampered.loc[future_slice, "spy"] *= 0.45
    macro_tampered["spy_ret"] = macro_tampered["spy"].pct_change()
    macro_tampered.loc[future_slice, "vix"] += 40.0
    macro_tampered["vix_chg_5d"] = macro_tampered["vix"].pct_change(5)

    ds_tampered = MarketDataset(
        open=open_tampered,
        high=high_tampered,
        low=low_tampered,
        close=close_tampered,
        volume=vol_tampered,
        dollar_volume=close_tampered * vol_tampered,
        returns=close_tampered.pct_change(fill_method=None),
        macro=macro_tampered,
        sectors=ds_orig.sectors,
    )

    raw_orig = compute_raw_factors(ds_orig)
    raw_tamp = compute_raw_factors(ds_tampered)

    proc_orig = preprocess_factor_panel(raw_orig, sectors=ds_orig.sectors)
    proc_tamp = preprocess_factor_panel(raw_tamp, sectors=ds_tampered.sectors)

    for name in raw_orig:
        orig_hist = raw_orig[name].loc[:cutoff_date].to_numpy(dtype=float)
        tamp_hist = raw_tamp[name].loc[:cutoff_date].to_numpy(dtype=float)
        assert np.allclose(orig_hist, tamp_hist, atol=1e-12, rtol=1e-12, equal_nan=True), (
            f"原始因子 {name} 检测到前视偏差泄露！"
        )

        p_orig = proc_orig[name].loc[:cutoff_date].to_numpy(dtype=float)
        p_tamp = proc_tamp[name].loc[:cutoff_date].to_numpy(dtype=float)
        assert np.allclose(p_orig, p_tamp, atol=1e-12, rtol=1e-12, equal_nan=True), (
            f"预处理后因子 {name} 检测到前视偏差泄露！"
        )
