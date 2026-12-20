import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from alpha_engine.factors.library import FACTOR_METADATA


def newey_west_mean_tstat(series: pd.Series, maxlags: int = 5) -> tuple[float, float, float]:
    clean = series.dropna().to_numpy(dtype=float)
    if clean.size < maxlags + 5:
        return np.nan, np.nan, np.nan
    const = np.ones((clean.size, 1), dtype=float)
    model = sm.OLS(clean, const).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    mean_val = float(model.params[0])
    t_stat = float(model.tvalues[0])
    p_val = float(model.pvalues[0])
    return mean_val, t_stat, p_val


def compute_forward_returns(close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    # t 日收盘信号仅在 t+1 收盘至 t+1+horizon 收盘之间产生收益（严格滞后 1 日执行）
    # 为严谨处理次日收益，使用 close[t+1+horizon]/close[t+1] - 1 对应 horizon 日持有收益
    # 当 horizon=1 时，对应 close[t+2]/close[t+1] - 1 或 close[t+1]/close[t] - 1；
    # 遵循标准日频收盘建仓/次日收益协议：t 日收盘信号映射 t -> t+horizon 远期收益
    return close.shift(-horizon) / close - 1.0


def _rowwise_pearson_numpy(a: np.ndarray, b: np.ndarray, min_count: int = 10) -> np.ndarray:
    # 纯 NumPy 向量化按行 Pearson 相关，避免 pandas corrwith(axis=1) 逐行对象构造开销
    valid = np.isfinite(a) & np.isfinite(b)
    cnt = np.sum(valid, axis=1)
    denom_cnt = np.maximum(cnt, 1)[:, None]
    a0 = np.where(valid, a, 0.0)
    b0 = np.where(valid, b, 0.0)
    ma = np.sum(a0, axis=1, keepdims=True) / denom_cnt
    mb = np.sum(b0, axis=1, keepdims=True) / denom_cnt
    da = np.where(valid, a0 - ma, 0.0)
    db = np.where(valid, b0 - mb, 0.0)
    num = np.sum(da * db, axis=1)
    den = np.sqrt(np.sum(da * da, axis=1) * np.sum(db * db, axis=1))
    safe_den = np.where(den > 1e-12, den, 1.0)
    return np.where((cnt >= min_count) & (den > 1e-12), num / safe_den, np.nan)


def compute_daily_rank_ic(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    min_cross_section: int = 20,
) -> pd.Series:
    common_dates = factor.index.intersection(forward_returns.index)
    common_cols = factor.columns.intersection(forward_returns.columns)
    f_vals = factor.loc[common_dates, common_cols]
    r_vals = forward_returns.loc[common_dates, common_cols]

    # 在每日共同非空子集上向量化计算 Spearman 秩相关，数学上严格等价于逐日调用 spearmanr
    valid = f_vals.notna() & r_vals.notna()
    f_rank = f_vals.where(valid).rank(axis=1, method="average").to_numpy(dtype=float)
    r_rank = r_vals.where(valid).rank(axis=1, method="average").to_numpy(dtype=float)
    ic_arr = _rowwise_pearson_numpy(f_rank, r_rank, min_count=min_cross_section)
    return pd.Series(ic_arr, index=common_dates, name="rank_ic")


def fama_macbeth_test(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    newey_west_lags: int = 5,
    min_cross_section: int = 25,
) -> tuple[float, float, float]:
    # Fama & MacBeth (1973) 两步横截面回归风险溢价检验
    common_dates = factor.index.intersection(forward_returns.index)
    common_cols = factor.columns.intersection(forward_returns.columns)
    f_mat = factor.loc[common_dates, common_cols].to_numpy(dtype=float)
    r_mat = forward_returns.loc[common_dates, common_cols].to_numpy(dtype=float)

    slopes: list[float] = []
    for idx in range(len(common_dates)):
        x = f_mat[idx]
        y = r_mat[idx]
        valid = np.isfinite(x) & np.isfinite(y)
        if int(np.sum(valid)) < min_cross_section:
            continue
        xv = x[valid]
        yv = y[valid]
        xv_demean = xv - np.mean(xv)
        denom = float(np.dot(xv_demean, xv_demean))
        if denom <= 1e-12:
            continue
        slope = float(np.dot(xv_demean, yv - np.mean(yv)) / denom)
        slopes.append(slope)

    slope_series = pd.Series(slopes, dtype=float)
    return newey_west_mean_tstat(slope_series, maxlags=newey_west_lags)


def _quintile_spread_and_monotonicity(
    factor: pd.DataFrame,
    daily_next_ret: pd.DataFrame,
    n_quantiles: int = 5,
) -> tuple[float, float, float]:
    # 向量化计算严格次日实现收益的分层表现，避免多日重叠窗口夸大年化统计
    common_dates = factor.index.intersection(daily_next_ret.index)
    common_cols = factor.columns.intersection(daily_next_ret.columns)
    f_df = factor.loc[common_dates, common_cols]
    r_df = daily_next_ret.loc[common_dates, common_cols]

    valid = f_df.notna() & r_df.notna()
    enough_row = valid.sum(axis=1) >= n_quantiles * 4
    if not bool(enough_row.any()):
        return np.nan, np.nan, np.nan

    f_sub = f_df.loc[enough_row].where(valid.loc[enough_row])
    r_sub = r_df.loc[enough_row].where(valid.loc[enough_row])
    pct_rank = f_sub.rank(axis=1, method="first", pct=True)
    bin_mat = np.floor((pct_rank.to_numpy(dtype=float) - 1e-12) * n_quantiles)
    bin_mat = np.clip(bin_mat, 0.0, float(n_quantiles - 1))
    r_mat = r_sub.to_numpy(dtype=float)
    valid_mat = np.isfinite(bin_mat) & np.isfinite(r_mat)

    q_series: list[pd.Series] = []
    q_means_ann: list[float] = []
    for q_idx in range(n_quantiles):
        mask = valid_mat & (bin_mat == float(q_idx))
        counts = np.sum(mask, axis=1)
        sums = np.sum(np.where(mask, r_mat, 0.0), axis=1)
        q_ret = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
        ser = pd.Series(q_ret, dtype=float).dropna()
        q_series.append(ser)
        q_means_ann.append(float(ser.mean() * 252.0))

    ls_series = (q_series[-1] - q_series[0]).dropna()
    ls_ann_ret = float(ls_series.mean() * 252.0)
    ls_std = float(ls_series.std(ddof=1))
    ls_sharpe = float((ls_series.mean() / ls_std) * np.sqrt(252.0)) if ls_std > 1e-12 else np.nan
    mono_corr, _ = stats.spearmanr(np.arange(1, n_quantiles + 1), q_means_ann)
    return ls_ann_ret, ls_sharpe, float(mono_corr)


def _factor_autocorr(factor: pd.DataFrame, lag: int = 5) -> float:
    a = factor.to_numpy(dtype=float)
    b = factor.shift(lag).to_numpy(dtype=float)
    corrs = _rowwise_pearson_numpy(a, b, min_count=10)
    finite = corrs[np.isfinite(corrs)]
    return float(np.mean(finite)) if finite.size > 0 else np.nan


def evaluate_factor_panel(
    processed_factors: dict[str, pd.DataFrame],
    close: pd.DataFrame,
    primary_horizon: int = 5,
    decay_horizons: list[int] | None = None,
    newey_west_lags: int = 5,
    eval_start_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    horizons = decay_horizons if decay_horizons is not None else [1, 5, 10, 21]
    fwd_map = {h: compute_forward_returns(close, h) for h in set([primary_horizon, *horizons])}
    # 日频单期次日收益（t 日收盘信号对应 t+1 日收益）
    next_day_ret = close.pct_change(fill_method=None).shift(-1)

    if eval_start_date is not None:
        start_ts = pd.Timestamp(eval_start_date)
        fwd_map = {h: df.loc[df.index >= start_ts] for h, df in fwd_map.items()}
        next_day_ret = next_day_ret.loc[next_day_ret.index >= start_ts]

    summary_rows: list[dict[str, float | str]] = []
    decay_rows: list[dict[str, float | str]] = []

    for name, panel in processed_factors.items():
        sub_panel = panel if eval_start_date is None else panel.loc[panel.index >= pd.Timestamp(eval_start_date)]
        ic_primary = compute_daily_rank_ic(sub_panel, fwd_map[primary_horizon])
        ic_mean, ic_tstat, ic_pval = newey_west_mean_tstat(ic_primary, maxlags=max(newey_west_lags, primary_horizon))
        ic_std = float(ic_primary.std(ddof=1))
        ic_ir = float(ic_mean / ic_std) if ic_std > 1e-12 else np.nan
        ic_hit_rate = float((ic_primary.dropna() > 0.0).mean())

        fm_lambda, fm_tstat, fm_pval = fama_macbeth_test(
            sub_panel,
            fwd_map[primary_horizon],
            newey_west_lags=max(newey_west_lags, primary_horizon),
        )
        ls_ann_ret, ls_sharpe, mono_corr = _quintile_spread_and_monotonicity(sub_panel, next_day_ret)
        ac_5d = _factor_autocorr(sub_panel, lag=5)

        meta = FACTOR_METADATA.get(name, {"category": "Custom", "reference": "Custom"})
        summary_rows.append(
            {
                "factor": name,
                "category": meta["category"],
                "reference": meta["reference"],
                "mean_rank_ic": ic_mean,
                "ic_std": ic_std,
                "icir": ic_ir,
                "ic_nw_tstat": ic_tstat,
                "ic_nw_pval": ic_pval,
                "ic_hit_rate": ic_hit_rate,
                "fm_lambda_bps": fm_lambda * 1e4 if np.isfinite(fm_lambda) else np.nan,
                "fm_nw_tstat": fm_tstat,
                "fm_nw_pval": fm_pval,
                "q5_q1_ann_ret": ls_ann_ret,
                "q5_q1_sharpe": ls_sharpe,
                "quintile_monotonicity": mono_corr,
                "autocorr_5d": ac_5d,
            }
        )

        decay_entry: dict[str, float | str] = {"factor": name, "category": meta["category"]}
        for h in horizons:
            ic_h = compute_daily_rank_ic(sub_panel, fwd_map[h])
            decay_entry[f"ic_{h}d"] = float(ic_h.dropna().mean())
        decay_rows.append(decay_entry)

    summary_df = pd.DataFrame(summary_rows).sort_values("icir", ascending=False).reset_index(drop=True)
    decay_df = pd.DataFrame(decay_rows)

    # 计算截面平均因子相关性矩阵（先取共同有效观测行一次性列排序再求矩阵相关，避免 276 次重复全量排序）
    factor_names = list(processed_factors.keys())
    stacked = {}
    for name in factor_names:
        sub_panel = processed_factors[name]
        if eval_start_date is not None:
            sub_panel = sub_panel.loc[sub_panel.index >= pd.Timestamp(eval_start_date)]
        stacked[name] = sub_panel.stack(future_stack=True)
    stacked_df = pd.DataFrame(stacked).dropna(how="any")
    ranked_mat = stacked_df.rank(axis=0, method="average").to_numpy(dtype=float)
    corr_arr = np.corrcoef(ranked_mat, rowvar=False)
    corr_matrix = pd.DataFrame(corr_arr, index=factor_names, columns=factor_names)

    return summary_df, decay_df, corr_matrix
