from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

EULER_MASCHERONI = 0.5772156649015329


def _sr_standard_error(
    sr_non_ann: float,
    n_obs: int,
    skewness: float,
    kurtosis_pearson: float,
) -> float:
    # Bailey & López de Prado (2012) 非正态分布下的夏普比率渐近标准误
    # 注意 kurtosis_pearson 为未减 3 的四阶中心矩（正态分布为 3.0）
    if n_obs <= 2:
        raise ValueError("样本观测数量必须大于 2")
    var_term = (
        1.0
        - skewness * sr_non_ann
        + ((kurtosis_pearson - 1.0) / 4.0) * (sr_non_ann**2)
    )
    if var_term <= 0.0:
        var_term = 1e-12
    return float(np.sqrt(var_term / (n_obs - 1.0)))


def probabilistic_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    benchmark_sr_annual: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n_obs = arr.size
    if n_obs < 10:
        return np.nan

    std = float(np.std(arr, ddof=1))
    if std <= 1e-12:
        return np.nan

    sr = float(np.mean(arr) / std)
    sr_bench = benchmark_sr_annual / np.sqrt(periods_per_year)
    skew = float(stats.skew(arr, bias=False))
    kurt_pearson = float(stats.kurtosis(arr, fisher=False, bias=False))
    se = _sr_standard_error(sr, n_obs, skew, kurt_pearson)
    return float(stats.norm.cdf((sr - sr_bench) / se))


def minimum_track_record_length(
    returns: pd.Series | np.ndarray,
    benchmark_sr_annual: float = 0.0,
    confidence: float = 0.95,
    periods_per_year: int = 252,
) -> float:
    # 达到给定置信水平所需的最短历史观测长度（以交易日计）
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 10:
        return np.nan

    std = float(np.std(arr, ddof=1))
    if std <= 1e-12:
        return np.nan

    sr = float(np.mean(arr) / std)
    sr_bench = benchmark_sr_annual / np.sqrt(periods_per_year)
    if sr <= sr_bench:
        return np.inf

    skew = float(stats.skew(arr, bias=False))
    kurt_pearson = float(stats.kurtosis(arr, fisher=False, bias=False))
    z_alpha = float(stats.norm.ppf(confidence))
    numer = 1.0 - skewness_term(sr, skew, kurt_pearson)
    min_trl = 1.0 + max(numer, 1e-12) * ((z_alpha / (sr - sr_bench)) ** 2)
    return float(min_trl)


def skewness_term(sr_non_ann: float, skew: float, kurt_pearson: float) -> float:
    return skew * sr_non_ann - ((kurt_pearson - 1.0) / 4.0) * (sr_non_ann**2)


def expected_max_sharpe_ratio(n_trials: int, sr_variance: float) -> float:
    # Bailey & López de Prado (2014, JPM) 零假设下多次独立试验期望最大夏普比率
    if n_trials <= 1 or sr_variance <= 0.0:
        return 0.0
    sr_std = float(np.sqrt(sr_variance))
    z1 = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e)))
    return sr_std * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)


def deflated_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    trial_sharpe_ratios_annual: list[float] | np.ndarray,
    n_effective_trials: int | None = None,
    periods_per_year: int = 252,
) -> dict[str, float]:
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n_obs = arr.size
    if n_obs < 10:
        return {"dsr": np.nan, "sr_zero_annual": np.nan, "sr_observed_annual": np.nan, "n_trials": 0.0}

    trials_ann = np.asarray(trial_sharpe_ratios_annual, dtype=float)
    trials_ann = trials_ann[np.isfinite(trials_ann)]
    m_trials = int(n_effective_trials if n_effective_trials is not None else max(1, trials_ann.size))

    std = float(np.std(arr, ddof=1))
    sr_obs = float(np.mean(arr) / std) if std > 1e-12 else 0.0
    sr_obs_ann = sr_obs * np.sqrt(periods_per_year)

    trials_non_ann = trials_ann / np.sqrt(periods_per_year)
    sr_var = float(np.var(trials_non_ann, ddof=1)) if trials_non_ann.size > 1 else 0.0
    sr_zero = expected_max_sharpe_ratio(m_trials, sr_var)
    sr_zero_ann = sr_zero * np.sqrt(periods_per_year)

    skew = float(stats.skew(arr, bias=False))
    kurt_pearson = float(stats.kurtosis(arr, fisher=False, bias=False))
    se = _sr_standard_error(sr_obs, n_obs, skew, kurt_pearson)
    dsr_val = float(stats.norm.cdf((sr_obs - sr_zero) / se))

    return {
        "dsr": dsr_val,
        "sr_zero_annual": sr_zero_ann,
        "sr_observed_annual": sr_obs_ann,
        "n_trials": float(m_trials),
    }


def compute_cscv_pbo(
    strategy_returns: pd.DataFrame,
    n_subperiods: int = 12,
) -> dict[str, float | list[float]]:
    # Bailey, Borwein, López de Prado & Zhu (2017) CSCV 回测过拟合概率 (PBO)
    if n_subperiods % 2 != 0 or n_subperiods < 4:
        raise ValueError("n_subperiods 必须为大于等于 4 的偶数")

    clean = strategy_returns.dropna(how="any")
    n_obs, n_strats = clean.shape
    if n_strats < 2:
        raise ValueError("CSCV 至少需要 2 个候选策略进行横向比较")
    if n_obs < n_subperiods * 20:
        raise ValueError("样本长度不足以划分为指定数量的子期")

    # 截断使各子期长度完全一致
    usable = (n_obs // n_subperiods) * n_subperiods
    mat = clean.iloc[-usable:].to_numpy(dtype=float)
    blocks = np.split(mat, n_subperiods, axis=0)
    half = n_subperiods // 2

    logits: list[float] = []
    oos_rel_ranks: list[float] = []
    is_best_sharpes: list[float] = []
    oos_selected_sharpes: list[float] = []

    all_indices = set(range(n_subperiods))
    for is_combo in combinations(range(n_subperiods), half):
        oos_combo = sorted(all_indices.difference(is_combo))
        is_mat = np.vstack([blocks[i] for i in is_combo])
        oos_mat = np.vstack([blocks[i] for i in oos_combo])

        is_std = np.std(is_mat, axis=0, ddof=1)
        oos_std = np.std(oos_mat, axis=0, ddof=1)
        is_sr = np.where(is_std > 1e-12, np.mean(is_mat, axis=0) / is_std, -np.inf)
        oos_sr = np.where(oos_std > 1e-12, np.mean(oos_mat, axis=0) / oos_std, -np.inf)

        best_idx = int(np.argmax(is_sr))
        # 在 OOS 中对全部候选策略按夏普比率升序排名，计算样本内冠军的相对分位 omega_bar
        ranks = stats.rankdata(oos_sr, method="average")
        omega_bar = float(ranks[best_idx] / (n_strats + 1.0))
        omega_bar = min(max(omega_bar, 1e-6), 1.0 - 1e-6)
        logit_val = float(np.log(omega_bar / (1.0 - omega_bar)))

        logits.append(logit_val)
        oos_rel_ranks.append(omega_bar)
        is_best_sharpes.append(float(is_sr[best_idx] * np.sqrt(252.0)))
        oos_selected_sharpes.append(float(oos_sr[best_idx] * np.sqrt(252.0)))

    logits_arr = np.asarray(logits, dtype=float)
    pbo = float(np.mean(logits_arr < 0.0))
    prob_oos_loss = float(np.mean(np.asarray(oos_selected_sharpes) < 0.0))

    return {
        "pbo": pbo,
        "prob_oos_loss": prob_oos_loss,
        "median_logit": float(np.median(logits_arr)),
        "mean_oos_relative_rank": float(np.mean(oos_rel_ranks)),
        "n_combinations": float(len(logits)),
        "logits": logits,
        "is_best_sharpes": is_best_sharpes,
        "oos_selected_sharpes": oos_selected_sharpes,
    }


def diebold_mariano_test(
    loss_model_a: pd.Series,
    loss_model_b: pd.Series,
    maxlags: int = 5,
) -> tuple[float, float]:
    # Diebold & Mariano (1995) 样本外预测精度检验（负统计量表示模型 A 损失更低）
    aligned = pd.concat([loss_model_a.rename("a"), loss_model_b.rename("b")], axis=1).dropna()
    if len(aligned) < maxlags + 10:
        return np.nan, np.nan
    diff = (aligned["a"] - aligned["b"]).to_numpy(dtype=float)
    const = np.ones((diff.size, 1), dtype=float)
    fit = sm.OLS(diff, const).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return float(fit.tvalues[0]), float(fit.pvalues[0])
