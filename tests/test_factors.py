import numpy as np
import pandas as pd
from scipy import stats

from alpha_engine.factors.diagnostics import compute_daily_rank_ic
from alpha_engine.factors.library import _corwin_schultz_spread
from alpha_engine.factors.preprocess import (
    cross_sectional_rank_normalize,
    neutralize_by_sector,
)


def test_corwin_schultz_non_negative_and_monotonic() -> None:
    dates = pd.bdate_range("2022-01-03", periods=80)
    base = pd.DataFrame({"A": np.full(80, 100.0), "B": np.full(80, 100.0)}, index=dates)

    # A 股日内极差更窄，B 股日内极差更宽，预期 B 的有效价差估计显著高于 A
    rng = np.random.default_rng(11)
    walk = np.cumprod(1.0 + rng.normal(0.0, 0.005, size=(80, 1)), axis=0)
    mid = pd.DataFrame({"A": 100.0 * walk[:, 0], "B": 100.0 * walk[:, 0]}, index=dates)
    high = pd.DataFrame({"A": mid["A"] * 1.004, "B": mid["B"] * 1.035}, index=dates)
    low = pd.DataFrame({"A": mid["A"] * 0.996, "B": mid["B"] * 0.965}, index=dates)

    spread = _corwin_schultz_spread(high, low, window=21).dropna()
    assert (spread >= 0.0).all().all()
    assert float(spread["B"].mean()) > float(spread["A"].mean())
    assert base.shape == mid.shape


def test_sector_neutralize_and_rank_bounds() -> None:
    rng = np.random.default_rng(55)
    dates = pd.bdate_range("2023-01-03", periods=10)
    tickers = [f"S{i}" for i in range(12)]
    sectors = pd.Series({t: f"Sec_{i % 3}" for i, t in enumerate(tickers)})
    raw = pd.DataFrame(rng.normal(0.0, 2.0, size=(10, 12)), index=dates, columns=tickers)
    raw.iloc[:, :4] += 10.0

    neut = neutralize_by_sector(raw, sectors=sectors)
    for sec in sectors.unique():
        cols = sectors[sectors == sec].index
        sec_means = neut[cols].mean(axis=1)
        assert np.allclose(sec_means.to_numpy(), 0.0, atol=1e-12)

    ranked = cross_sectional_rank_normalize(neut)
    assert float(ranked.min().min()) >= -1.0 - 1e-12
    assert float(ranked.max().max()) <= 1.0 + 1e-12


def test_vectorized_rank_ic_matches_scipy() -> None:
    rng = np.random.default_rng(707)
    dates = pd.bdate_range("2023-01-03", periods=15)
    tickers = [f"S{i}" for i in range(30)]
    f_df = pd.DataFrame(rng.normal(0.0, 1.0, size=(15, 30)), index=dates, columns=tickers)
    r_df = pd.DataFrame(rng.normal(0.0, 0.02, size=(15, 30)), index=dates, columns=tickers)
    f_df.iloc[3, :4] = np.nan
    r_df.iloc[7, 5:9] = np.nan

    vec_ic = compute_daily_rank_ic(f_df, r_df, min_cross_section=20)
    for dt in dates:
        valid = f_df.loc[dt].notna() & r_df.loc[dt].notna()
        ref_ic, _ = stats.spearmanr(f_df.loc[dt, valid], r_df.loc[dt, valid])
        assert abs(float(vec_ic.loc[dt]) - float(ref_ic)) < 1e-12
