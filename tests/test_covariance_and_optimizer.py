import numpy as np
import pandas as pd

from alpha_engine.portfolio.covariance import estimate_ledoit_wolf_cov
from alpha_engine.portfolio.optimizers import (
    convex_qp_portfolio_weights,
    hrp_long_short_weights,
)


def _make_covariance_fixture(seed: int = 42, n_days: int = 120, n_assets: int = 44) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    tickers = [f"A{i:02d}" for i in range(n_assets)]
    sectors = pd.Series({t: f"Sec_{i % 4}" for i, t in enumerate(tickers)}, name="sector")

    factors = rng.normal(0.0, 0.012, size=(n_days, 3))
    loadings = rng.normal(0.8, 0.4, size=(3, n_assets))
    noise = rng.normal(0.0, 0.008, size=(n_days, n_assets))
    rets = pd.DataFrame(factors @ loadings + noise, index=dates, columns=tickers)
    return rets, sectors


def test_ledoit_wolf_improves_condition_number() -> None:
    rets, _ = _make_covariance_fixture(n_days=80, n_assets=50)
    est = estimate_ledoit_wolf_cov(rets, annualize=False)

    assert 0.0 < est.shrinkage <= 1.0
    assert np.allclose(est.cov_lw, est.cov_lw.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(est.cov_lw)
    assert float(np.min(eigvals)) > 0.0
    assert est.cond_lw < est.cond_sample


def test_hrp_long_short_dollar_neutral_and_leverage() -> None:
    rets, _ = _make_covariance_fixture()
    est = estimate_ledoit_wolf_cov(rets, annualize=False)
    rng = np.random.default_rng(7)
    signal = pd.Series(rng.normal(0.0, 1.0, size=len(est.tickers)), index=est.tickers)

    w = hrp_long_short_weights(
        signal=signal,
        cov_matrix=est.cov_lw,
        cov_tickers=est.tickers,
        target_gross_leverage=2.0,
        max_single_weight=0.10,
    )
    assert abs(float(w.sum())) < 1e-8
    assert float(w.abs().sum()) <= 2.0 + 1e-6
    assert float(w.abs().max()) <= 0.10 + 1e-6


def test_convex_qp_constraints_and_l1_no_trade_zone() -> None:
    rets, sectors = _make_covariance_fixture(n_days=200, n_assets=44)
    est = estimate_ledoit_wolf_cov(rets, annualize=False)
    tickers = est.tickers
    rng = np.random.default_rng(99)

    signal = pd.Series(rng.normal(0.0, 1.0, size=len(tickers)), index=tickers)
    betas = pd.Series(rng.uniform(0.6, 1.6, size=len(tickers)), index=tickers)
    prev_w = pd.Series(0.0, index=tickers)
    adv = pd.Series(rng.uniform(5e7, 5e8, size=len(tickers)), index=tickers)
    vol = rets.std(ddof=1)

    w_low_tc = convex_qp_portfolio_weights(
        signal=signal,
        cov_lw=est.cov_lw,
        cov_tickers=tickers,
        betas=betas,
        sectors=sectors,
        prev_weights=prev_w,
        adv_dollar=adv,
        asset_vol_daily=vol,
        target_gross_leverage=2.0,
        max_single_weight=0.05,
        max_sector_net_exposure=0.02,
        max_beta_exposure=0.04,
        risk_aversion=6.0,
        turnover_penalty_bps=2.0,
        impact_penalty_coeff=0.02,
    )

    # 严格检验全部机构级风控约束
    assert abs(float(w_low_tc.sum())) < 1e-4
    assert float(w_low_tc.abs().sum()) <= 2.0 + 1e-4
    assert float(w_low_tc.abs().max()) <= 0.05 + 1e-4
    assert abs(float(np.dot(betas.to_numpy(), w_low_tc.to_numpy()))) <= 0.04 + 1e-4
    for sec_name in sectors.unique():
        sec_sum = float(w_low_tc[sectors == sec_name].sum())
        assert abs(sec_sum) <= 0.02 + 1e-4

    # 检验 L1 换手惩罚诱导不交易区间：对轻微扰动后的信号，高成本惩罚换手率严格更低
    perturbed_signal = signal + pd.Series(rng.normal(0.0, 0.25, size=len(tickers)), index=tickers)
    w_rebal_low = convex_qp_portfolio_weights(
        signal=perturbed_signal,
        cov_lw=est.cov_lw,
        cov_tickers=tickers,
        betas=betas,
        sectors=sectors,
        prev_weights=w_low_tc,
        adv_dollar=adv,
        asset_vol_daily=vol,
        turnover_penalty_bps=1.0,
    )
    w_rebal_high = convex_qp_portfolio_weights(
        signal=perturbed_signal,
        cov_lw=est.cov_lw,
        cov_tickers=tickers,
        betas=betas,
        sectors=sectors,
        prev_weights=w_low_tc,
        adv_dollar=adv,
        asset_vol_daily=vol,
        turnover_penalty_bps=60.0,
    )
    to_low = float((w_rebal_low - w_low_tc).abs().sum())
    to_high = float((w_rebal_high - w_low_tc).abs().sum())
    assert to_high < to_low
