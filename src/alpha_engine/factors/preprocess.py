import numpy as np
import pandas as pd


def mad_winsorize(panel: pd.DataFrame, mad_multiplier: float = 5.0) -> pd.DataFrame:
    # 按交易日横截面执行 MAD 缩尾，避免单个异常值扭曲模型权重
    med = panel.median(axis=1)
    mad = panel.sub(med, axis=0).abs().median(axis=1)
    scale = (1.4826 * mad * mad_multiplier).replace(0.0, np.nan)
    lower = med - scale
    upper = med + scale
    clipped = panel.clip(lower=lower, upper=upper, axis=0)
    return clipped.where(scale.notna(), panel)


def neutralize_by_sector(panel: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    # 通过 GICS 行业指示矩阵乘法向量化扣除截面行业均值，避免转置后按数千日期逐列 groupby 开销
    aligned_sectors = sectors.reindex(panel.columns)
    if aligned_sectors.isna().any():
        missing = list(aligned_sectors[aligned_sectors.isna()].index)
        raise KeyError(f"行业中性化时缺少行业映射: {missing}")

    vals = panel.to_numpy(dtype=float)
    valid = np.isfinite(vals)
    vals_zero = np.where(valid, vals, 0.0)

    unique_secs = pd.unique(aligned_sectors)
    sec_mat = np.column_stack([(aligned_sectors == sec).to_numpy(dtype=float) for sec in unique_secs])

    sec_sums = vals_zero @ sec_mat
    sec_counts = valid.astype(float) @ sec_mat
    sec_means = np.where(sec_counts > 0.0, sec_sums / np.maximum(sec_counts, 1.0), np.nan)
    expanded_means = sec_means @ sec_mat.T
    neutralized = np.where(valid, vals - expanded_means, np.nan)
    return pd.DataFrame(neutralized, index=panel.index, columns=panel.columns)


def cross_sectional_rank_normalize(panel: pd.DataFrame) -> pd.DataFrame:
    # 遵循 Gu, Kelly & Xiu (2020, RFS) 将截面特征秩映射至 [-1, 1] 均匀分布区间
    ranks = panel.rank(axis=1, method="average", pct=True)
    return 2.0 * ranks - 1.0


def preprocess_factor_panel(
    raw_factors: dict[str, pd.DataFrame],
    sectors: pd.Series,
    mad_multiplier: float = 5.0,
    neutralize_sector: bool = True,
) -> dict[str, pd.DataFrame]:
    processed: dict[str, pd.DataFrame] = {}
    for name, df in raw_factors.items():
        cleaned = df.replace([np.inf, -np.inf], np.nan)
        cleaned = mad_winsorize(cleaned, mad_multiplier=mad_multiplier)
        if neutralize_sector:
            cleaned = neutralize_by_sector(cleaned, sectors=sectors)
        processed[name] = cross_sectional_rank_normalize(cleaned)
    return processed
