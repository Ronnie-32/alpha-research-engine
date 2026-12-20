from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.neural_network import MLPRegressor

from alpha_engine.config import ExperimentConfig
from alpha_engine.data.market_data import MarketDataset
from alpha_engine.factors.preprocess import mad_winsorize, neutralize_by_sector
from alpha_engine.validation.purged_cv import PurgedKFold


@dataclass(frozen=True)
class WalkForwardResult:
    predictions: dict[str, pd.DataFrame]
    target_panel: pd.DataFrame
    feature_importance: pd.DataFrame
    retrain_dates: list[pd.Timestamp]
    selected_hyperparams: pd.DataFrame


def _cross_sectional_rank_ic(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    date_codes: np.ndarray,
    min_n: int = 20,
) -> float:
    df = pd.DataFrame({"d": date_codes, "y": y_true, "p": y_pred})
    grp = df.groupby("d", sort=False)
    counts = grp["y"].transform("count")
    df = df.loc[counts >= min_n]
    if df.empty:
        return -np.inf
    grp2 = df.groupby("d", sort=False)
    ry = grp2["y"].rank(method="average")
    rp = grp2["p"].rank(method="average")
    ry_c = ry - ry.groupby(df["d"]).transform("mean")
    rp_c = rp - rp.groupby(df["d"]).transform("mean")
    num = (ry_c * rp_c).groupby(df["d"]).sum()
    den = np.sqrt((ry_c.pow(2)).groupby(df["d"]).sum() * (rp_c.pow(2)).groupby(df["d"]).sum())
    corrs = (num / den.replace(0.0, np.nan)).dropna()
    return float(corrs.mean()) if not corrs.empty else -np.inf


def _rank_scale_rowwise(panel: pd.DataFrame) -> pd.DataFrame:
    ranks = panel.rank(axis=1, method="average", pct=True)
    return 2.0 * ranks - 1.0


def build_feature_target_panel(
    processed_factors: dict[str, pd.DataFrame],
    dataset: MarketDataset,
    forward_horizon: int,
    winsor_mad_multiplier: float = 5.0,
) -> tuple[pd.DataFrame, list[str], list[str], pd.DataFrame]:
    close = dataset.close
    sectors = dataset.sectors
    dates = close.index

    # 遵循 Gu, Kelly & Xiu (2020) 与 Gârleanu & Pedersen (2013) 信号估计与组合风险中性解耦原则：
    # 训练目标采用 GICS 行业中性化后的远期超额收益率，避免对目标直接扣除滚动估计 Beta 引入额外噪声
    raw_fwd = close.shift(-forward_horizon) / close - 1.0
    target_neutral = neutralize_by_sector(raw_fwd, sectors=sectors)
    target_clean = mad_winsorize(target_neutral, mad_multiplier=winsor_mad_multiplier)

    # 为每条样本精确记录其标签实现结束日期 label_end_date = dates[idx + forward_horizon]
    label_end_map: dict[pd.Timestamp, pd.Timestamp] = {}
    for idx in range(len(dates) - forward_horizon):
        label_end_map[dates[idx]] = dates[idx + forward_horizon]

    factor_names = list(processed_factors.keys())
    stacked_cols: dict[str, pd.Series] = {}
    for name in factor_names:
        stacked_cols[name] = processed_factors[name].stack(future_stack=True)
    stacked_cols["target"] = target_clean.stack(future_stack=True)

    panel_df = pd.DataFrame(stacked_cols)
    panel_df.index.names = ["date", "ticker"]

    # 仅使用截至 t 日历史 252 日滚动统计量构造宏观状态特征，杜绝任何未来信息
    macro = dataset.macro.reindex(dates)
    vix_roll_mean = macro["vix"].rolling(252, min_periods=63).mean()
    vix_roll_std = macro["vix"].rolling(252, min_periods=63).std().replace(0.0, np.nan)
    vix_z = ((macro["vix"] - vix_roll_mean) / vix_roll_std).clip(-3.0, 3.0)

    ts_roll_mean = macro["term_spread"].rolling(252, min_periods=63).mean()
    ts_roll_std = macro["term_spread"].rolling(252, min_periods=63).std().replace(0.0, np.nan)
    ts_z = ((macro["term_spread"] - ts_roll_mean) / ts_roll_std).clip(-3.0, 3.0)

    vix_chg = macro["vix_chg_5d"].clip(-0.5, 0.5)

    date_level = panel_df.index.get_level_values("date")
    panel_df["macro_vix_z"] = date_level.map(vix_z)
    panel_df["macro_term_spread_z"] = date_level.map(ts_z)
    panel_df["macro_vix_chg_5d"] = date_level.map(vix_chg)
    panel_df["label_end_date"] = date_level.map(label_end_map)

    macro_names = ["macro_vix_z", "macro_term_spread_z", "macro_vix_chg_5d"]
    panel_df = panel_df.dropna(subset=factor_names)
    return panel_df, factor_names, macro_names, target_clean


def _tune_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    train_dates: pd.DatetimeIndex,
    train_end_dates: pd.DatetimeIndex,
    alphas: list[float],
    cv_splitter: PurgedKFold,
) -> float:
    date_codes = pd.Categorical(train_dates).codes
    best_alpha = alphas[0]
    best_score = -np.inf

    splits = list(cv_splitter.split(train_dates, train_end_dates))
    for alpha in alphas:
        fold_scores: list[float] = []
        for tr_idx, va_idx in splits:
            model = Ridge(alpha=alpha)
            model.fit(x_train[tr_idx], y_train[tr_idx])
            pred = model.predict(x_train[va_idx])
            fold_scores.append(_cross_sectional_rank_ic(y_train[va_idx], pred, date_codes[va_idx]))
        mean_score = float(np.mean(fold_scores))
        if mean_score > best_score:
            best_score = mean_score
            best_alpha = alpha
    return best_alpha


def _tune_elasticnet(
    x_train: np.ndarray,
    y_train: np.ndarray,
    train_dates: pd.DatetimeIndex,
    train_end_dates: pd.DatetimeIndex,
    alphas: list[float],
    l1_ratios: list[float],
    cv_splitter: PurgedKFold,
    seed: int,
) -> tuple[float, float]:
    date_codes = pd.Categorical(train_dates).codes
    best_pair = (alphas[0], l1_ratios[0])
    best_score = -np.inf

    splits = list(cv_splitter.split(train_dates, train_end_dates))
    for alpha in alphas:
        for l1_ratio in l1_ratios:
            fold_scores: list[float] = []
            for tr_idx, va_idx in splits:
                model = ElasticNet(
                    alpha=alpha,
                    l1_ratio=l1_ratio,
                    max_iter=2000,
                    random_state=seed,
                )
                model.fit(x_train[tr_idx], y_train[tr_idx])
                pred = model.predict(x_train[va_idx])
                fold_scores.append(_cross_sectional_rank_ic(y_train[va_idx], pred, date_codes[va_idx]))
            mean_score = float(np.mean(fold_scores))
            if mean_score > best_score:
                best_score = mean_score
                best_pair = (alpha, l1_ratio)
    return best_pair


def run_walk_forward_models(
    processed_factors: dict[str, pd.DataFrame],
    dataset: MarketDataset,
    config: ExperimentConfig,
) -> WalkForwardResult:
    panel_df, factor_names, macro_names, target_panel = build_feature_target_panel(
        processed_factors=processed_factors,
        dataset=dataset,
        forward_horizon=config.factors.forward_horizon_days,
        winsor_mad_multiplier=config.factors.winsor_mad_multiplier,
    )

    all_features = factor_names + macro_names
    all_dates = pd.DatetimeIndex(sorted(panel_df.index.get_level_values("date").unique()))
    first_valid_date = all_dates[0]
    oos_start_target = first_valid_date + pd.DateOffset(years=config.models.initial_train_years)
    oos_dates = all_dates[all_dates >= oos_start_target]
    if len(oos_dates) < 126:
        raise RuntimeError("样本外测试交易日数量不足，请扩大历史数据区间或缩短初始训练窗口")

    retrain_step = config.models.retrain_frequency_days
    retrain_positions = list(range(0, len(oos_dates), retrain_step))
    retrain_dates = [oos_dates[pos] for pos in retrain_positions]

    model_names = ["EqualWeight", "Ridge", "ElasticNet", "Huber", "LightGBM", "MLP_NN", "Ensemble"]
    pred_records: dict[str, list[pd.Series]] = {name: [] for name in model_names}
    importance_records: list[dict[str, float | str]] = []
    hyperparam_records: list[dict[str, float | str]] = []

    cv_splitter = PurgedKFold(
        n_splits=min(5, config.validation.n_splits),
        embargo_pct=config.validation.embargo_pct,
    )
    seed = config.project.seed

    date_index_vals = panel_df.index.get_level_values("date")
    # 在训练集中采样严格非重叠的 h 日网格，消除相邻交易日远期收益标签重叠引发的有效样本量膨胀
    horizon = config.factors.forward_horizon_days
    non_overlapping_dates = set(all_dates[::horizon])
    non_overlap_mask = date_index_vals.isin(non_overlapping_dates)

    for block_idx, pos in enumerate(retrain_positions):
        retrain_dt = oos_dates[pos]
        next_pos = retrain_positions[block_idx + 1] if block_idx + 1 < len(retrain_positions) else len(oos_dates)
        block_dates = oos_dates[pos:next_pos]

        # 严格零泄露切片：训练样本的标签结束日必须 <= 重训练日 retrain_dt，且仅使用非重叠收益窗口
        train_mask = (
            non_overlap_mask
            & panel_df["label_end_date"].notna()
            & (panel_df["label_end_date"] <= retrain_dt)
            & panel_df["target"].notna()
        )
        train_df = panel_df.loc[train_mask].dropna(subset=all_features + ["target"])
        test_mask = date_index_vals.isin(block_dates)
        test_df = panel_df.loc[test_mask].dropna(subset=all_features)

        if train_df.empty or test_df.empty:
            continue

        x_tr_lin = train_df[factor_names].to_numpy(dtype=float)
        x_te_lin = test_df[factor_names].to_numpy(dtype=float)
        x_tr_all = train_df[all_features].to_numpy(dtype=float)
        x_te_all = test_df[all_features].to_numpy(dtype=float)
        y_tr = train_df["target"].to_numpy(dtype=float)

        train_dates = pd.DatetimeIndex(train_df.index.get_level_values("date"))
        train_end_dates = pd.DatetimeIndex(train_df["label_end_date"])

        # 1. EqualWeight 零参数经济学先验基准
        pred_eq = np.mean(x_te_lin, axis=1)

        # 2. Ridge (PurgedKFold 选最优 alpha)
        best_ridge_alpha = _tune_ridge(
            x_tr_lin, y_tr, train_dates, train_end_dates, config.models.ridge_alphas, cv_splitter
        )
        ridge_model = Ridge(alpha=best_ridge_alpha)
        ridge_model.fit(x_tr_lin, y_tr)
        pred_ridge = ridge_model.predict(x_te_lin)

        # 3. ElasticNet (PurgedKFold 选最优 alpha, l1_ratio)
        best_en_alpha, best_en_l1 = _tune_elasticnet(
            x_tr_lin,
            y_tr,
            train_dates,
            train_end_dates,
            config.models.elasticnet_alphas,
            config.models.elasticnet_l1_ratios,
            cv_splitter,
            seed=seed,
        )
        en_model = ElasticNet(
            alpha=best_en_alpha,
            l1_ratio=best_en_l1,
            max_iter=2000,
            random_state=seed,
        )
        en_model.fit(x_tr_lin, y_tr)
        pred_en = en_model.predict(x_te_lin)

        # 4. Huber 抗厚尾稳健线性回归
        huber_model = HuberRegressor(
            epsilon=config.models.huber_epsilon,
            alpha=best_ridge_alpha,
            max_iter=500,
        )
        huber_model.fit(x_tr_lin, y_tr)
        pred_huber = huber_model.predict(x_te_lin)

        # 5. LightGBM 捕捉因子间非线性及宏观状态交互
        lgbm_params = dict(config.models.lgbm_params)
        lgbm_model = lgb.LGBMRegressor(**lgbm_params)
        lgbm_model.fit(x_tr_all, y_tr)
        pred_lgbm = lgbm_model.predict(x_te_all)

        # 6. MLP_NN 多随机种子 Bagging 神经网络（复现 Gu-Kelly-Xiu 2020 降低方差范式）
        mlp_preds_bag: list[np.ndarray] = []
        base_mlp_params = dict(config.models.mlp_params)
        base_mlp_params["hidden_layer_sizes"] = tuple(base_mlp_params["hidden_layer_sizes"])
        for seed_offset in (0, 17, 37):
            params = dict(base_mlp_params)
            params["random_state"] = seed + seed_offset
            mlp = MLPRegressor(**params)
            mlp.fit(x_tr_all, y_tr)
            mlp_preds_bag.append(mlp.predict(x_te_all))
        pred_mlp = np.mean(mlp_preds_bag, axis=0)

        idx = test_df.index
        pred_records["EqualWeight"].append(pd.Series(pred_eq, index=idx))
        pred_records["Ridge"].append(pd.Series(pred_ridge, index=idx))
        pred_records["ElasticNet"].append(pd.Series(pred_en, index=idx))
        pred_records["Huber"].append(pd.Series(pred_huber, index=idx))
        pred_records["LightGBM"].append(pd.Series(pred_lgbm, index=idx))
        pred_records["MLP_NN"].append(pd.Series(pred_mlp, index=idx))

        # 记录 LightGBM 增益特征重要性与 Ridge 系数幅度
        lgb_gain = lgbm_model.booster_.feature_importance(importance_type="gain")
        lgb_gain_norm = lgb_gain / np.sum(lgb_gain) if np.sum(lgb_gain) > 0 else lgb_gain
        ridge_abs = np.abs(ridge_model.coef_)
        ridge_abs_norm = ridge_abs / np.sum(ridge_abs) if np.sum(ridge_abs) > 0 else ridge_abs

        for f_idx, fname in enumerate(all_features):
            importance_records.append(
                {
                    "retrain_date": retrain_dt.strftime("%Y-%m-%d"),
                    "feature": fname,
                    "lgbm_gain_share": float(lgb_gain_norm[f_idx]),
                    "ridge_abs_share": float(ridge_abs_norm[f_idx]) if f_idx < len(factor_names) else 0.0,
                }
            )

        hyperparam_records.append(
            {
                "retrain_date": retrain_dt.strftime("%Y-%m-%d"),
                "n_train_rows": float(len(train_df)),
                "ridge_alpha": float(best_ridge_alpha),
                "elasticnet_alpha": float(best_en_alpha),
                "elasticnet_l1_ratio": float(best_en_l1),
            }
        )
        if (block_idx + 1) % 8 == 0 or (block_idx + 1) == len(retrain_positions):
            print(
                f"    Walk-Forward 进度: {block_idx + 1}/{len(retrain_positions)} "
                f"(截止 {retrain_dt.strftime('%Y-%m-%d')}, 独立训练样本={len(train_df)})",
                flush=True,
            )

    predictions: dict[str, pd.DataFrame] = {}
    for name in ["EqualWeight", "Ridge", "ElasticNet", "Huber", "LightGBM", "MLP_NN"]:
        combined = pd.concat(pred_records[name]).sort_index()
        predictions[name] = combined.unstack(level="ticker").sort_index()

    # 7. Rank-Averaged Ensemble：融合正则化线性低方差核与非线性交互模型
    ensemble_components = ["Ridge", "ElasticNet", "Huber", "LightGBM", "MLP_NN"]
    ensemble_weights = [0.30, 0.25, 0.20, 0.15, 0.10]
    ranked_components = [
        w * _rank_scale_rowwise(predictions[m])
        for m, w in zip(ensemble_components, ensemble_weights)
    ]
    ensemble_panel = sum(ranked_components)
    predictions["Ensemble"] = ensemble_panel

    imp_df = pd.DataFrame(importance_records)
    agg_importance = (
        imp_df.groupby("feature", as_index=False)[["lgbm_gain_share", "ridge_abs_share"]]
        .mean()
        .sort_values("lgbm_gain_share", ascending=False)
        .reset_index(drop=True)
    )

    return WalkForwardResult(
        predictions=predictions,
        target_panel=target_panel,
        feature_importance=agg_importance,
        retrain_dates=retrain_dates,
        selected_hyperparams=pd.DataFrame(hyperparam_records),
    )
