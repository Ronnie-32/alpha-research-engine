import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def _enforce_leverage_and_neutrality(
    weights: np.ndarray,
    target_gross_leverage: float,
    max_single_weight: float,
) -> np.ndarray:
    w = weights - np.mean(weights)
    w = np.clip(w, -max_single_weight, max_single_weight)
    # 迭代重新居中并限制单票权重上限
    for _ in range(5):
        w = w - np.mean(w)
        w = np.clip(w, -max_single_weight, max_single_weight)
    gross = float(np.sum(np.abs(w)))
    if gross <= 1e-12:
        return np.zeros_like(w)
    scale = min(target_gross_leverage / gross, max_single_weight / max(float(np.max(np.abs(w))), 1e-12))
    return w * scale


def decile_long_short_weights(
    signal: pd.Series,
    target_gross_leverage: float = 2.0,
    quantile: float = 0.20,
    max_single_weight: float = 0.08,
) -> pd.Series:
    valid = signal.dropna()
    n = len(valid)
    weights = pd.Series(0.0, index=signal.index)
    if n < 10:
        return weights

    k = max(2, int(np.floor(n * quantile)))
    ordered = valid.sort_values()
    short_names = ordered.index[:k]
    long_names = ordered.index[-k:]

    leg_weight = min((target_gross_leverage / 2.0) / k, max_single_weight)
    weights.loc[long_names] = leg_weight
    weights.loc[short_names] = -leg_weight
    return weights


def vol_scaled_long_short_weights(
    signal: pd.Series,
    asset_vol: pd.Series,
    sectors: pd.Series,
    target_gross_leverage: float = 2.0,
    max_single_weight: float = 0.05,
) -> pd.Series:
    valid_idx = signal.dropna().index.intersection(asset_vol.dropna().index)
    weights = pd.Series(0.0, index=signal.index)
    if len(valid_idx) < 10:
        return weights

    sig = signal.loc[valid_idx].copy()
    sec = sectors.reindex(valid_idx)
    # 行业内去均值再做倒数波动率加权
    sig_sec_neutral = sig - sig.groupby(sec).transform("mean")
    inv_vol = 1.0 / asset_vol.loc[valid_idx].clip(lower=1e-4)
    raw_w = sig_sec_neutral * inv_vol
    clean_w = _enforce_leverage_and_neutrality(
        raw_w.to_numpy(dtype=float),
        target_gross_leverage=target_gross_leverage,
        max_single_weight=max_single_weight,
    )
    weights.loc[valid_idx] = clean_w
    return weights


def _hrp_long_only_weights(cov_sub: np.ndarray) -> np.ndarray:
    # López de Prado (2016, JPM) 层次风险平价核心算法：聚类 -> 准对角化 -> 递归二分
    n = cov_sub.shape[0]
    if n == 1:
        return np.array([1.0], dtype=float)
    if n == 2:
        ivp = 1.0 / np.clip(np.diag(cov_sub), 1e-12, None)
        return ivp / np.sum(ivp)

    diag_std = np.sqrt(np.clip(np.diag(cov_sub), 1e-12, None))
    corr = cov_sub / np.outer(diag_std, diag_std)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(0.5 * (dist + dist.T), checks=False)
    link = linkage(condensed, method="ward")
    sort_ix = list(leaves_list(link))

    w = np.ones(n, dtype=float)
    clusters: list[list[int]] = [sort_ix]

    while clusters:
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            split = len(cluster) // 2
            left = cluster[:split]
            right = cluster[split:]

            cov_l = cov_sub[np.ix_(left, left)]
            cov_r = cov_sub[np.ix_(right, right)]

            ivp_l = 1.0 / np.clip(np.diag(cov_l), 1e-12, None)
            ivp_l /= np.sum(ivp_l)
            var_l = float(ivp_l @ cov_l @ ivp_l)

            ivp_r = 1.0 / np.clip(np.diag(cov_r), 1e-12, None)
            ivp_r /= np.sum(ivp_r)
            var_r = float(ivp_r @ cov_r @ ivp_r)

            alpha = 1.0 - var_l / max(var_l + var_r, 1e-12)
            w[left] *= alpha
            w[right] *= 1.0 - alpha

            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    return w / np.sum(w)


def hrp_long_short_weights(
    signal: pd.Series,
    cov_matrix: np.ndarray,
    cov_tickers: list[str],
    target_gross_leverage: float = 2.0,
    max_single_weight: float = 0.05,
    leg_quantile: float = 0.35,
) -> pd.Series:
    weights = pd.Series(0.0, index=signal.index)
    common = [t for t in cov_tickers if t in signal.index and np.isfinite(signal.loc[t])]
    if len(common) < 12:
        return weights

    ticker_to_pos = {t: i for i, t in enumerate(cov_tickers)}
    sub_sig = signal.loc[common].sort_values()
    k = max(4, int(np.floor(len(common) * leg_quantile)))
    short_names = list(sub_sig.index[:k])
    long_names = list(sub_sig.index[-k:])

    long_pos = [ticker_to_pos[t] for t in long_names]
    short_pos = [ticker_to_pos[t] for t in short_names]

    w_long = _hrp_long_only_weights(cov_matrix[np.ix_(long_pos, long_pos)])
    w_short = _hrp_long_only_weights(cov_matrix[np.ix_(short_pos, short_pos)])

    # 将多头腿与空头腿各自按目标杠杆一半缩放，并限制单票权重后重归一化
    half_lev = target_gross_leverage / 2.0
    w_long = np.minimum(w_long * half_lev, max_single_weight)
    w_short = np.minimum(w_short * half_lev, max_single_weight)
    common_leg = min(float(np.sum(w_long)), float(np.sum(w_short)))
    if common_leg > 1e-12:
        w_long = w_long * (common_leg / float(np.sum(w_long)))
        w_short = w_short * (common_leg / float(np.sum(w_short)))

    for t, val in zip(long_names, w_long):
        weights.loc[t] = float(val)
    for t, val in zip(short_names, w_short):
        weights.loc[t] = -float(val)

    return weights


def convex_qp_portfolio_weights(
    signal: pd.Series,
    cov_lw: np.ndarray,
    cov_tickers: list[str],
    betas: pd.Series,
    sectors: pd.Series,
    prev_weights: pd.Series,
    adv_dollar: pd.Series,
    asset_vol_daily: pd.Series,
    target_gross_leverage: float = 2.0,
    max_single_weight: float = 0.04,
    max_sector_net_exposure: float = 0.02,
    max_beta_exposure: float = 0.05,
    risk_aversion: float = 8.0,
    turnover_penalty_bps: float = 15.0,
    impact_penalty_coeff: float = 0.05,
    assumed_ic: float = 0.05,
    rebalances_per_year: float = 12.0,
) -> pd.Series:
    # 基于 Grinold-Kahn (1999) Alpha 映射与 Boyd et al. (2017) 交易成本感知凸二次规划
    common = [t for t in cov_tickers if t in signal.index and np.isfinite(signal.loc[t])]
    out = pd.Series(0.0, index=signal.index)
    n = len(common)
    if n < 15:
        return out

    ticker_to_pos = {t: i for i, t in enumerate(cov_tickers)}
    idx = [ticker_to_pos[t] for t in common]
    sigma_daily = cov_lw[np.ix_(idx, idx)]
    sigma_ann = 0.5 * (sigma_daily + sigma_daily.T) * 252.0

    sig_vec = signal.loc[common].to_numpy(dtype=float)
    sig_std = float(np.std(sig_vec, ddof=1))
    if sig_std <= 1e-12:
        return prev_weights.reindex(signal.index).fillna(0.0)
    z_score = (sig_vec - float(np.mean(sig_vec))) / sig_std

    # Grinold-Kahn Fundamental Law: 年化预期 Alpha = IC * sqrt(rebalances_per_year) * vol_ann * z_score
    vol_daily_vec = asset_vol_daily.reindex(common).fillna(float(asset_vol_daily.median())).clip(lower=1e-4).to_numpy(dtype=float)
    vol_ann_vec = vol_daily_vec * np.sqrt(252.0)
    alpha_ann = assumed_ic * np.sqrt(rebalances_per_year) * vol_ann_vec * z_score

    beta_vec = betas.reindex(common).fillna(1.0).to_numpy(dtype=float)
    w_prev = prev_weights.reindex(common).fillna(0.0).to_numpy(dtype=float)

    # 基于日均成交额相对倒数构造个股二次冲击惩罚权重（流动性越低，调仓惩罚越高）
    adv_vals = adv_dollar.reindex(common).fillna(float(adv_dollar.median())).clip(lower=1e6).to_numpy(dtype=float)
    rel_illiquidity = np.clip(float(np.median(adv_vals)) / adv_vals, 0.25, 4.0)
    impact_weights = impact_penalty_coeff * vol_ann_vec * rel_illiquidity * (rebalances_per_year / 12.0)

    # 将单次换手成本按真实年化调仓频率折算至与年化 Alpha/方差同一量纲
    tc_rate_ann = (turnover_penalty_bps / 1e4) * rebalances_per_year

    w = cp.Variable(n)
    delta_w = w - w_prev

    expected_return = alpha_ann @ w
    variance_term = 0.5 * risk_aversion * cp.quad_form(w, cp.psd_wrap(sigma_ann))
    linear_tc = tc_rate_ann * cp.norm1(delta_w)
    quad_impact = cp.sum(cp.multiply(impact_weights, cp.square(delta_w)))

    objective = cp.Maximize(expected_return - variance_term - linear_tc - quad_impact)

    constraints = [
        cp.sum(w) == 0.0,
        cp.norm1(w) <= target_gross_leverage,
        w <= max_single_weight,
        w >= -max_single_weight,
        beta_vec @ w <= max_beta_exposure,
        beta_vec @ w >= -max_beta_exposure,
    ]

    sec_aligned = sectors.reindex(common)
    for sec_name in sec_aligned.unique():
        sec_mask = (sec_aligned == sec_name).to_numpy(dtype=float)
        if float(np.sum(sec_mask)) >= 2.0:
            constraints.append(sec_mask @ w <= max_sector_net_exposure)
            constraints.append(sec_mask @ w >= -max_sector_net_exposure)

    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.CLARABEL, warm_start=False)

    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w.value is None:
        raise RuntimeError(f"CVXPY 凸优化求解失败，状态为: {problem.status}")

    w_opt = np.asarray(w.value, dtype=float)
    # 清理极小数值噪音
    w_opt = np.where(np.abs(w_opt) < 1e-6, 0.0, w_opt)
    out.loc[common] = w_opt
    return out
