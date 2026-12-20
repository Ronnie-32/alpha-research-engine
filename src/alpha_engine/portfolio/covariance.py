from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


@dataclass(frozen=True)
class CovarianceEstimate:
    cov_lw: np.ndarray
    cov_sample: np.ndarray
    shrinkage: float
    cond_lw: float
    cond_sample: float
    tickers: list[str]


def estimate_ledoit_wolf_cov(
    returns_window: pd.DataFrame,
    annualize: bool = False,
) -> CovarianceEstimate:
    # 仅使用历史窗口收益矩阵计算 Ledoit-Wolf 收缩协方差并与样本协方差条件数对比
    clean = returns_window.dropna(axis=1, how="all").copy()
    col_means = clean.mean(axis=0)
    clean = clean.fillna(col_means).fillna(0.0)

    x = clean.to_numpy(dtype=float)
    if x.shape[0] < 30 or x.shape[1] < 2:
        raise ValueError(f"协方差估计历史窗口维度不足: {x.shape}")

    lw = LedoitWolf(assume_centered=False).fit(x)
    scale = 252.0 if annualize else 1.0
    cov_lw = 0.5 * (lw.covariance_ + lw.covariance_.T) * scale
    cov_sample = np.cov(x, rowvar=False, ddof=1) * scale
    cov_sample = 0.5 * (cov_sample + cov_sample.T)

    # 数值正定性微调，确保对称正定特征值严格大于 0
    eigvals_lw = np.linalg.eigvalsh(cov_lw)
    if float(np.min(eigvals_lw)) <= 1e-12:
        cov_lw = cov_lw + (1e-10 - float(np.min(eigvals_lw))) * np.eye(cov_lw.shape[0])

    cond_lw = float(np.linalg.cond(cov_lw))
    cond_sample = float(np.linalg.cond(cov_sample))

    return CovarianceEstimate(
        cov_lw=cov_lw,
        cov_sample=cov_sample,
        shrinkage=float(lw.shrinkage_),
        cond_lw=cond_lw,
        cond_sample=cond_sample,
        tickers=list(clean.columns),
    )


def estimate_rolling_betas(
    returns_window: pd.DataFrame,
    market_window: pd.Series,
    vasicek_prior_weight: float = 0.15,
) -> pd.Series:
    # Vasicek 收缩市场 Beta，避免高估极端个股 Beta 造成优化器对冲过度
    aligned_mkt = market_window.reindex(returns_window.index).dropna()
    aligned_ret = returns_window.reindex(aligned_mkt.index)
    mkt_var = float(aligned_mkt.var(ddof=1))
    if mkt_var <= 1e-12:
        return pd.Series(1.0, index=returns_window.columns)

    mkt_centered = aligned_mkt.to_numpy(dtype=float) - float(aligned_mkt.mean())
    betas: dict[str, float] = {}
    for col in returns_window.columns:
        series = aligned_ret[col].to_numpy(dtype=float)
        valid = np.isfinite(series)
        if int(np.sum(valid)) < 30:
            betas[col] = 1.0
            continue
        r_c = series[valid] - float(np.mean(series[valid]))
        m_c = mkt_centered[valid]
        denom = float(np.dot(m_c, m_c))
        raw_beta = float(np.dot(r_c, m_c) / denom) if denom > 1e-12 else 1.0
        shrunk = (1.0 - vasicek_prior_weight) * raw_beta + vasicek_prior_weight * 1.0
        betas[col] = float(np.clip(shrunk, 0.2, 2.5))

    return pd.Series(betas, index=returns_window.columns, name="beta")
