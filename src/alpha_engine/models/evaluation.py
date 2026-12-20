import numpy as np
import pandas as pd

from alpha_engine.factors.diagnostics import (
    _rowwise_pearson_numpy,
    compute_daily_rank_ic,
    newey_west_mean_tstat,
)
from alpha_engine.validation.overfitting import diebold_mariano_test


def _cross_sectional_r2_oos(pred: pd.DataFrame, target: pd.DataFrame) -> float:
    # 遵循 Gu, Kelly & Xiu (2020) 无截距样本外 R^2_OOS = 1 - sum((y - y_hat)^2) / sum(y^2)
    # 由于 EqualWeight 预测在 [-1, 1] 尺度，先做按全期滚动不泄露缩放不适用于非收益尺度模型，
    # 仅对直接以收益率尺度的监督模型报告原生 R^2_OOS，对所有模型额外报告截面相关平方 R^2_CS
    common_dates = pred.index.intersection(target.index)
    common_cols = pred.columns.intersection(target.columns)
    p = pred.loc[common_dates, common_cols].to_numpy(dtype=float)
    y = target.loc[common_dates, common_cols].to_numpy(dtype=float)
    mask = np.isfinite(p) & np.isfinite(y)
    if int(np.sum(mask)) == 0:
        return np.nan
    mse = float(np.sum((y[mask] - p[mask]) ** 2))
    denom = float(np.sum(y[mask] ** 2))
    return 1.0 - mse / denom if denom > 1e-12 else np.nan


def _daily_mse_series(pred: pd.DataFrame, target: pd.DataFrame) -> pd.Series:
    common_dates = pred.index.intersection(target.index)
    common_cols = pred.columns.intersection(target.columns)
    diff_sq = (target.loc[common_dates, common_cols] - pred.loc[common_dates, common_cols]) ** 2
    return diff_sq.mean(axis=1).dropna()


def _daily_rank_loss_series(pred: pd.DataFrame, target: pd.DataFrame) -> pd.Series:
    # 跨模型统一可比的每日截面排序损失：1 - Spearman Rank IC
    ic = compute_daily_rank_ic(pred, target)
    return (1.0 - ic).dropna()


def evaluate_model_predictions(
    predictions: dict[str, pd.DataFrame],
    target_panel: pd.DataFrame,
    newey_west_lags: int = 5,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    rows: list[dict[str, float | str]] = []
    ic_series_map: dict[str, pd.Series] = {}

    baseline_name = "EqualWeight"
    baseline_rank_loss = _daily_rank_loss_series(predictions[baseline_name], target_panel)
    ridge_mse = _daily_mse_series(predictions["Ridge"], target_panel)

    return_scale_models = {"Ridge", "ElasticNet", "Huber", "LightGBM", "MLP_NN"}

    for name, pred_df in predictions.items():
        ic_series = compute_daily_rank_ic(pred_df, target_panel)
        ic_series_map[name] = ic_series

        ic_mean, ic_tstat, ic_pval = newey_west_mean_tstat(ic_series, maxlags=newey_west_lags)
        ic_std = float(ic_series.std(ddof=1))
        ic_ir = float(ic_mean / ic_std) if ic_std > 1e-12 else np.nan
        hit_rate = float((ic_series.dropna() > 0.0).mean())

        r2_oos = _cross_sectional_r2_oos(pred_df, target_panel) if name in return_scale_models else np.nan

        # 与 EqualWeight 基准对比排序损失的 Diebold-Mariano 检验
        if name == baseline_name:
            dm_rank_t, dm_rank_p = 0.0, 1.0
        else:
            model_rank_loss = (1.0 - ic_series).dropna()
            dm_rank_t, dm_rank_p = diebold_mariano_test(
                model_rank_loss, baseline_rank_loss, maxlags=newey_west_lags
            )

        # 与 Ridge 线性基准对比 MSE 的 Diebold-Mariano 检验
        if name in return_scale_models and name != "Ridge":
            dm_mse_t, dm_mse_p = diebold_mariano_test(
                _daily_mse_series(pred_df, target_panel), ridge_mse, maxlags=newey_west_lags
            )
        else:
            dm_mse_t, dm_mse_p = (0.0, 1.0) if name == "Ridge" else (np.nan, np.nan)

        # 预测信号的 5 日自相关（衡量模型信号稳定性与潜在换手率）
        ac_arr = _rowwise_pearson_numpy(
            pred_df.to_numpy(dtype=float),
            pred_df.shift(5).to_numpy(dtype=float),
            min_count=10,
        )
        sig_ac5 = float(np.nanmean(ac_arr)) if np.any(np.isfinite(ac_arr)) else np.nan

        rows.append(
            {
                "model": name,
                "mean_oos_rank_ic": ic_mean,
                "ic_std": ic_std,
                "icir": ic_ir,
                "ic_nw_tstat": ic_tstat,
                "ic_nw_pval": ic_pval,
                "ic_hit_rate": hit_rate,
                "r2_oos_pct": r2_oos * 100.0 if np.isfinite(r2_oos) else np.nan,
                "dm_vs_eq_rank_t": dm_rank_t,
                "dm_vs_eq_rank_p": dm_rank_p,
                "dm_vs_ridge_mse_t": dm_mse_t,
                "dm_vs_ridge_mse_p": dm_mse_p,
                "signal_autocorr_5d": sig_ac5,
                "n_oos_days": float(ic_series.dropna().size),
            }
        )

    summary_df = pd.DataFrame(rows).sort_values("icir", ascending=False).reset_index(drop=True)
    return summary_df, ic_series_map
