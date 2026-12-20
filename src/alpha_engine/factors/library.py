import numpy as np
import pandas as pd
from scipy.linalg import eigh

from alpha_engine.data.market_data import MarketDataset
from alpha_engine.factors.preprocess import neutralize_by_sector

FACTOR_METADATA: dict[str, dict[str, str]] = {
    "mom_12_1": {"category": "Momentum & Reversal", "reference": "Jegadeesh & Titman (1993, JF)"},
    "mom_6_1": {"category": "Momentum & Reversal", "reference": "Jegadeesh & Titman (1993, JF)"},
    "rev_5d": {"category": "Momentum & Reversal", "reference": "Lehmann (1990, QJE)"},
    "rev_21d": {"category": "Momentum & Reversal", "reference": "Jegadeesh (1990, JF)"},
    "high_52w_ratio": {"category": "Momentum & Reversal", "reference": "George & Hwang (2004, JF)"},
    "idio_mom_6m": {"category": "Idiosyncratic Risk", "reference": "Blitz, Huij & Martens (2011, JEF)"},
    "ivol_21d": {"category": "Idiosyncratic Risk", "reference": "Ang et al. (2006, JF)"},
    "ivol_63d": {"category": "Idiosyncratic Risk", "reference": "Ang et al. (2006, JF)"},
    "downside_vol_63d": {"category": "Idiosyncratic Risk", "reference": "Ang, Chen & Xing (2006, RFS)"},
    "parkinson_vol_21d": {"category": "Range & Higher Moments", "reference": "Parkinson (1980, JB)"},
    "garman_klass_vol_21d": {"category": "Range & Higher Moments", "reference": "Garman & Klass (1980, JB)"},
    "max_ret_21d": {"category": "Range & Higher Moments", "reference": "Bali, Cakici & Whitelaw (2011, JFE)"},
    "skew_63d": {"category": "Range & Higher Moments", "reference": "Amaya et al. (2015, JFE)"},
    "amihud_illiq_21d": {"category": "Liquidity & Microstructure", "reference": "Amihud (2002, JFM)"},
    "corwin_schultz_spread_21d": {"category": "Liquidity & Microstructure", "reference": "Corwin & Schultz (2012, JF)"},
    "dollar_vol_shock_21d": {"category": "Liquidity & Microstructure", "reference": "Gervais, Kaniel & Mingelgrin (2001, JF)"},
    "pv_corr_21d": {"category": "Liquidity & Microstructure", "reference": "Kakushadze (2016, 101 Formulaic Alphas)"},
    "overnight_minus_intraday_21d": {"category": "Liquidity & Microstructure", "reference": "Lou, Polk & Skouras (2019, JFE)"},
    "bab_beta_126d": {"category": "Systematic Risk", "reference": "Frazzini & Pedersen (2014, JFE)"},
    "downside_beta_126d": {"category": "Systematic Risk", "reference": "Ang, Chen & Xing (2006, RFS)"},
    "sector_rel_rev_10d": {"category": "Statistical Arbitrage", "reference": "Lo & MacKinlay (1990, RFS)"},
    "sector_rel_mom_63d": {"category": "Statistical Arbitrage", "reference": "Moskowitz & Grinblatt (1999, JF)"},
    "ou_zscore_21d": {"category": "Statistical Arbitrage", "reference": "Avellaneda & Lee (2010, QF)"},
    "pca_residual_rev_21d": {"category": "Statistical Arbitrage", "reference": "Avellaneda & Lee (2010, QF)"},
}


def _rolling_market_beta(
    returns: pd.DataFrame,
    market_ret: pd.Series,
    window: int,
    min_periods: int,
) -> pd.DataFrame:
    mkt_var = market_ret.rolling(window=window, min_periods=min_periods).var()
    cov = returns.rolling(window=window, min_periods=min_periods).cov(market_ret)
    return cov.div(mkt_var.replace(0.0, np.nan), axis=0)


def _corwin_schultz_spread(high: pd.DataFrame, low: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    # 依据 Corwin & Schultz (2012, Journal of Finance) 由连续两日极差估计有效买卖价差
    eps = 1e-12
    log_hl = np.log((high / low.clip(lower=eps)).clip(lower=1.0))
    beta_t = log_hl.pow(2) + log_hl.shift(1).pow(2)

    high_2d = np.maximum(high, high.shift(1))
    low_2d = np.minimum(low, low.shift(1))
    gamma_t = np.log((high_2d / low_2d.clip(lower=eps)).clip(lower=1.0)).pow(2)

    denom = 3.0 - 2.0 * np.sqrt(2.0)
    alpha_t = (np.sqrt(2.0 * beta_t) - np.sqrt(beta_t)) / denom - np.sqrt(gamma_t / denom)
    alpha_pos = alpha_t.clip(lower=0.0)
    spread_daily = 2.0 * (np.exp(alpha_pos) - 1.0) / (1.0 + np.exp(alpha_pos))
    return spread_daily.rolling(window=window, min_periods=max(10, window // 2)).mean()


def _rolling_pca_residual_reversal(
    returns: pd.DataFrame,
    cov_window: int = 126,
    rev_window: int = 21,
    n_components: int = 3,
) -> pd.DataFrame:
    # 严格滚动历史窗口 [t - cov_window + 1, t] SVD 剥离隐性统计风险因子，零未来数据泄露
    values = returns.to_numpy(dtype=float)
    n_days, n_assets = values.shape
    out = np.full((n_days, n_assets), np.nan, dtype=float)

    for t in range(cov_window - 1, n_days):
        win = values[t - cov_window + 1 : t + 1]
        valid_mask = np.sum(np.isfinite(win), axis=0) >= int(cov_window * 0.85)
        if np.sum(valid_mask) <= n_components + 5:
            continue

        sub = win[:, valid_mask].copy()
        col_means = np.nanmean(sub, axis=0)
        nan_rows, nan_cols = np.where(~np.isfinite(sub))
        if nan_rows.size > 0:
            sub[nan_rows, nan_cols] = col_means[nan_cols]

        centered = sub - np.mean(sub, axis=0, keepdims=True)
        col_std = np.std(centered, axis=0, ddof=1)
        col_std = np.where(col_std > 1e-8, col_std, 1.0)
        normed = centered / col_std

        # 对对称 Gram 矩阵仅求解前 k 大特征向量，数学上严格等价于截断 SVD 正交投影 R @ V_k @ V_k.T
        m_valid = normed.shape[1]
        k = min(n_components, m_valid - 1)
        gram = normed.T @ normed
        _, eigvecs = eigh(gram, subset_by_index=[m_valid - k, m_valid - 1], check_finite=False)
        recon = (normed @ eigvecs) @ eigvecs.T
        residuals = (normed - recon) * col_std

        # 过去 rev_window 交易日残差累计收益取负号作为均值回归统计套利信号
        recent_res = residuals[-rev_window:, :]
        res_std = np.std(residuals, axis=0, ddof=1)
        cum_res = np.sum(recent_res, axis=0)
        z_rev = -cum_res / np.where(res_std > 1e-8, res_std * np.sqrt(rev_window), np.nan)
        out[t, valid_mask] = z_rev

    return pd.DataFrame(out, index=returns.index, columns=returns.columns)


def compute_raw_factors(dataset: MarketDataset) -> dict[str, pd.DataFrame]:
    close = dataset.close
    open_px = dataset.open
    high = dataset.high
    low = dataset.low
    volume = dataset.volume
    dollar_vol = dataset.dollar_volume
    ret = dataset.returns
    spy_ret = dataset.macro["spy_ret"].reindex(ret.index)
    sectors = dataset.sectors

    eps = 1e-12
    factors: dict[str, pd.DataFrame] = {}

    # 1. 动量与反转因子
    factors["mom_12_1"] = close.shift(21) / close.shift(252) - 1.0
    factors["mom_6_1"] = close.shift(21) / close.shift(126) - 1.0
    factors["rev_5d"] = -(close / close.shift(5) - 1.0)
    factors["rev_21d"] = -(close / close.shift(21) - 1.0)
    rolling_52w_high = close.rolling(window=252, min_periods=126).max()
    factors["high_52w_ratio"] = close / rolling_52w_high.clip(lower=eps)

    # 2. 特质动量与特质波动率（基于滚动 63 日市场回归残差）
    beta_63 = _rolling_market_beta(ret, spy_ret, window=63, min_periods=42)
    alpha_63 = ret.rolling(63, min_periods=42).mean() - beta_63.mul(
        spy_ret.rolling(63, min_periods=42).mean(), axis=0
    )
    idio_ret = ret - (alpha_63 + beta_63.mul(spy_ret, axis=0))

    idio_sum_6m = idio_ret.shift(21).rolling(window=105, min_periods=63).sum()
    idio_std_6m = idio_ret.shift(21).rolling(window=105, min_periods=63).std()
    factors["idio_mom_6m"] = idio_sum_6m / idio_std_6m.replace(0.0, np.nan)
    factors["ivol_21d"] = -idio_ret.rolling(window=21, min_periods=15).std()
    factors["ivol_63d"] = -idio_ret.rolling(window=63, min_periods=42).std()

    neg_ret = ret.clip(upper=0.0)
    factors["downside_vol_63d"] = -np.sqrt(
        neg_ret.pow(2).rolling(window=63, min_periods=42).mean()
    )

    # 3. 高低价极差波动率与高阶矩
    log_hl = np.log((high / low.clip(lower=eps)).clip(lower=1.0))
    log_co = np.log((close / open_px.clip(lower=eps)).clip(lower=eps))
    parkinson_var = log_hl.pow(2) / (4.0 * np.log(2.0))
    factors["parkinson_vol_21d"] = -np.sqrt(
        parkinson_var.rolling(window=21, min_periods=15).mean()
    )
    gk_var = 0.5 * log_hl.pow(2) - (2.0 * np.log(2.0) - 1.0) * log_co.pow(2)
    factors["garman_klass_vol_21d"] = -np.sqrt(
        gk_var.clip(lower=0.0).rolling(window=21, min_periods=15).mean()
    )
    factors["max_ret_21d"] = -ret.rolling(window=21, min_periods=15).max()
    factors["skew_63d"] = -ret.rolling(window=63, min_periods=42).skew()

    # 4. 流动性与市场微观结构代理
    illiq_daily = ret.abs() / dollar_vol.clip(lower=1.0)
    factors["amihud_illiq_21d"] = np.log(
        illiq_daily.rolling(window=21, min_periods=15).mean().clip(lower=eps)
    )
    factors["corwin_schultz_spread_21d"] = _corwin_schultz_spread(high, low, window=21)
    dvol_5 = dollar_vol.rolling(window=5, min_periods=3).mean()
    dvol_63 = dollar_vol.rolling(window=63, min_periods=42).mean()
    factors["dollar_vol_shock_21d"] = -np.log((dvol_5 / dvol_63.clip(lower=1.0)).clip(lower=eps))

    log_vol = np.log(volume.clip(lower=1.0))
    factors["pv_corr_21d"] = -close.rolling(window=21, min_periods=15).corr(log_vol)

    overnight_ret = open_px / close.shift(1).clip(lower=eps) - 1.0
    intraday_ret = close / open_px.clip(lower=eps) - 1.0
    factors["overnight_minus_intraday_21d"] = (
        overnight_ret.rolling(window=21, min_periods=15).sum()
        - intraday_ret.rolling(window=21, min_periods=15).sum()
    )

    # 5. 系统风险与 Beta 异象（Vasicek 收缩向先验 1.0 靠拢）
    raw_beta_126 = _rolling_market_beta(ret, spy_ret, window=126, min_periods=84)
    shrunk_beta_126 = 0.6 * raw_beta_126 + 0.4 * 1.0
    factors["bab_beta_126d"] = -shrunk_beta_126

    down_mask = spy_ret < 0.0
    ret_down = ret.where(down_mask)
    mkt_down = spy_ret.where(down_mask)
    factors["downside_beta_126d"] = -_rolling_market_beta(
        ret_down, mkt_down, window=126, min_periods=30
    )

    # 6. 统计套利与行业相对价值
    sector_excess_ret = neutralize_by_sector(ret, sectors=sectors)
    factors["sector_rel_rev_10d"] = -sector_excess_ret.rolling(window=10, min_periods=7).sum()
    factors["sector_rel_mom_63d"] = sector_excess_ret.rolling(window=63, min_periods=42).sum()

    ema_21 = close.ewm(span=21, adjust=False, min_periods=15).mean()
    std_21 = close.rolling(window=21, min_periods=15).std()
    factors["ou_zscore_21d"] = -(close - ema_21) / std_21.replace(0.0, np.nan)
    factors["pca_residual_rev_21d"] = _rolling_pca_residual_reversal(
        ret, cov_window=126, rev_window=21, n_components=3
    )

    return factors
