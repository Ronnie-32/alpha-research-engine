import numpy as np
import pandas as pd
import statsmodels.api as sm

from alpha_engine.portfolio.backtester import BacktestResult


def run_ff6_attribution(
    results: dict[str, BacktestResult],
    ff_factors: pd.DataFrame,
    newey_west_lags: int = 5,
) -> pd.DataFrame:
    # 零成本市场中性多空组合直接对 FF5 + UMD 日频因子回归，使用 Newey-West HAC 稳健标准误
    factor_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
    rows: list[dict[str, float | str]] = []

    for name, res in results.items():
        aligned = pd.concat([res.net_returns.rename("port_ret"), ff_factors[factor_cols]], axis=1).dropna()
        if len(aligned) < 60:
            raise RuntimeError(f"策略 {name} 与 Kenneth French 因子匹配样本不足 ({len(aligned)} 天)")

        y = aligned["port_ret"].to_numpy(dtype=float)
        x = sm.add_constant(aligned[factor_cols].to_numpy(dtype=float))
        fit = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": newey_west_lags})

        alpha_daily = float(fit.params[0])
        alpha_ann = alpha_daily * 252.0
        alpha_t = float(fit.tvalues[0])
        alpha_p = float(fit.pvalues[0])
        resid_vol_ann = float(np.std(fit.resid, ddof=len(factor_cols) + 1) * np.sqrt(252.0))
        info_ratio = float(alpha_ann / resid_vol_ann) if resid_vol_ann > 1e-12 else np.nan

        row: dict[str, float | str] = {
            "strategy": name,
            "alpha_ann": alpha_ann,
            "alpha_nw_tstat": alpha_t,
            "alpha_nw_pval": alpha_p,
            "information_ratio": info_ratio,
            "r_squared": float(fit.rsquared),
            "adj_r_squared": float(fit.rsquared_adj),
            "n_obs": float(len(aligned)),
        }
        for idx, col in enumerate(factor_cols, start=1):
            clean_col = col.lower().replace("-", "_")
            row[f"beta_{clean_col}"] = float(fit.params[idx])
            row[f"tstat_{clean_col}"] = float(fit.tvalues[idx])
        rows.append(row)

    return pd.DataFrame(rows)


def compute_sector_exposure_audit(
    results: dict[str, BacktestResult],
    sectors: pd.Series,
    spy_returns: pd.Series,
) -> pd.DataFrame:
    # 检验各策略在样本外实盘模拟中的行业中性化控制与实现市场 Beta
    rows: list[dict[str, float | str]] = []
    for name, res in results.items():
        w = res.weights_history
        aligned_sec = sectors.reindex(w.columns)
        unique_secs = pd.unique(aligned_sec)
        sec_mat = np.column_stack([(aligned_sec == sec).to_numpy(dtype=float) for sec in unique_secs])
        sec_exp = pd.DataFrame(
            w.fillna(0.0).to_numpy(dtype=float) @ sec_mat,
            index=w.index,
            columns=unique_secs,
        )

        max_abs_sec = float(sec_exp.abs().max().max())
        mean_abs_sec = float(sec_exp.abs().mean().mean())
        max_abs_net = float(w.sum(axis=1).abs().max())
        max_single_pos = float(w.abs().max().max())

        aligned_pair = pd.concat([res.net_returns.rename("p"), spy_returns.rename("m")], axis=1).dropna()
        mkt_var = float(aligned_pair["m"].var(ddof=1))
        realized_beta = float(aligned_pair["p"].cov(aligned_pair["m"]) / mkt_var) if mkt_var > 1e-12 else np.nan
        corr_spy = float(aligned_pair["p"].corr(aligned_pair["m"]))

        rows.append(
            {
                "strategy": name,
                "max_abs_net_exposure": max_abs_net,
                "max_abs_sector_exposure": max_abs_sec,
                "mean_abs_sector_exposure": mean_abs_sec,
                "max_single_position": max_single_pos,
                "realized_spy_beta": realized_beta,
                "corr_with_spy": corr_spy,
            }
        )
    return pd.DataFrame(rows)
