import math

import numpy as np
import pandas as pd

from alpha_engine.analytics.attribution import run_ff6_attribution
from alpha_engine.factors.diagnostics import fama_macbeth_test
from alpha_engine.portfolio.backtester import BacktestResult
from alpha_engine.validation.overfitting import (
    compute_cscv_pbo,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
)


def test_psr_and_dsr_monotonicity() -> None:
    rng = np.random.default_rng(10)
    strong_ret = rng.normal(0.0012, 0.008, size=1000)
    noise_ret = rng.normal(0.0, 0.01, size=1000)

    psr_strong = probabilistic_sharpe_ratio(strong_ret, benchmark_sr_annual=0.0)
    psr_noise = probabilistic_sharpe_ratio(noise_ret, benchmark_sr_annual=0.0)
    assert psr_strong > 0.99
    assert 0.15 < psr_noise < 0.85

    trials = [0.2, 0.5, 0.8, 1.1, 1.5, 2.0]
    dsr_few = deflated_sharpe_ratio(strong_ret, trial_sharpe_ratios_annual=trials, n_effective_trials=5)
    dsr_many = deflated_sharpe_ratio(strong_ret, trial_sharpe_ratios_annual=trials, n_effective_trials=100)
    assert dsr_many["sr_zero_annual"] > dsr_few["sr_zero_annual"]
    assert dsr_many["dsr"] <= dsr_few["dsr"]


def test_cscv_pbo_bounds_and_combinations() -> None:
    rng = np.random.default_rng(2026)
    n_days = 480
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    # 1 个真实正 Alpha 策略叠加 7 个纯噪声策略，验证 CSCV 组合数及低 PBO
    mat = rng.normal(0.0, 0.01, size=(n_days, 8))
    mat[:, 0] = rng.normal(0.0020, 0.009, size=n_days)
    df = pd.DataFrame(mat, index=dates, columns=[f"S{i}" for i in range(8)])

    res = compute_cscv_pbo(df, n_subperiods=8)
    assert int(res["n_combinations"]) == math.comb(8, 4)
    assert 0.0 <= float(res["pbo"]) <= 1.0
    assert float(res["pbo"]) < 0.25


def test_fama_macbeth_and_ff6_recovery() -> None:
    rng = np.random.default_rng(303)
    dates = pd.bdate_range("2021-01-04", periods=300)
    tickers = [f"T{i:02d}" for i in range(40)]

    # Fama-MacBeth 斜率精确还原检验
    factor = pd.DataFrame(rng.normal(0.0, 1.0, size=(300, 40)), index=dates, columns=tickers)
    true_slope = 0.004
    fwd_ret = true_slope * factor + rng.normal(0.0, 0.01, size=(300, 40))
    est_lambda, tstat, pval = fama_macbeth_test(factor, fwd_ret, newey_west_lags=3)
    assert abs(est_lambda - true_slope) < 0.001
    assert tstat > 5.0
    assert pval < 1e-4

    # FF6 回归精确还原已知年化 Alpha 与因子载荷
    cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
    ff = pd.DataFrame(rng.normal(0.0, 0.008, size=(300, 6)), index=dates, columns=cols)
    ff["RF"] = 0.0001
    true_alpha_daily = 0.0005
    port_ret = (
        true_alpha_daily
        + 0.05 * ff["Mkt-RF"]
        + 0.40 * ff["HML"]
        - 0.30 * ff["UMD"]
        + pd.Series(rng.normal(0.0, 0.0015, size=300), index=dates)
    )
    dummy_bt = BacktestResult(
        strategy_name="TestStrat",
        gross_returns=port_ret,
        net_returns=port_ret,
        turnover_one_way=pd.Series(0.0, index=dates),
        tc_drag=pd.Series(0.0, index=dates),
        weights_history=pd.DataFrame(0.0, index=dates, columns=tickers),
        traded_delta_w=pd.DataFrame(0.0, index=dates, columns=tickers),
        gross_leverage=pd.Series(2.0, index=dates),
        net_exposure=pd.Series(0.0, index=dates),
        cov_diagnostics=pd.DataFrame(),
    )
    attr = run_ff6_attribution({"TestStrat": dummy_bt}, ff_factors=ff, newey_west_lags=5)
    row = attr.iloc[0]
    assert abs(float(row["alpha_ann"]) - true_alpha_daily * 252.0) < 0.03
    assert abs(float(row["beta_hml"]) - 0.40) < 0.06
    assert abs(float(row["beta_umd"]) - (-0.30)) < 0.06
