import json
from pathlib import Path

import pandas as pd


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{val * 100.0:.{digits}f}%"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{val:.{digits}f}"


def build_resume_templates(
    root_dir: Path,
    repo_url: str = "https://github.com/Ronnie-32/alpha-research-engine",
) -> Path:
    tables_dir = root_dir / "results" / "tables"
    docs_dir = root_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    with (tables_dir / "experiment_summary.json").open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    strat_df = pd.read_csv(tables_dir / "strategy_performance.csv")
    ff6_df = pd.read_csv(tables_dir / "ff6_attribution.csv")
    exp_df = pd.read_csv(tables_dir / "exposure_audit.csv")
    dsr_df = pd.read_csv(tables_dir / "overfitting_dsr_audit.csv")
    model_df = pd.read_csv(tables_dir / "model_comparison.csv")

    ds = summary["dataset"]
    cov = summary["covariance_summary"]
    ovf = summary["overfitting_audit"]

    qp_row = strat_df[strat_df["strategy"] == "Convex_QP_Ensemble"].iloc[0]
    dec_row = strat_df[strat_df["strategy"] == "Decile_Ensemble"].iloc[0]
    qp_ff6 = ff6_df[ff6_df["strategy"] == "Convex_QP_Ensemble"].iloc[0]
    qp_exp = exp_df[exp_df["strategy"] == "Convex_QP_Ensemble"].iloc[0]
    qp_dsr = dsr_df[dsr_df["trial_name"] == "Convex_QP_Ensemble"].iloc[0]
    ens_model = model_df[model_df["model"] == "Ensemble"].iloc[0]

    lines = [
        "# 保研与哥大 MFE/MAFN 简历项目经历模板（真实实证指标直出）",
        "",
        "以下中英文项目经历模块严格依据 `results/tables/experiment_summary.json` 中的真实样本外实证结果生成，可直接嵌入一页学术/量化简历（Word 或 LaTeX `Jake's Resume` 模板）。",
        "",
        "---",
        "",
        "## 一、清北金工/金融硕士中文保研简历模块",
        "",
        "**截面机器学习 Alpha 挖掘、泄漏防护验证与交易成本感知凸优化组合引擎** | 独立研究者 & 开发者  ",
        f"开源仓库：{repo_url} | 数据周期：{ds['start_date']} – {ds['end_date']}（样本外 {ds['oos_start_date']} – {ds['oos_end_date']}）",
        "",
        f"- **数据工程与微观结构因子库**：基于标普 500 全 11 个 GICS 行业 {ds['n_tickers']} 只高流动性成分股（{ds['n_trading_days']} 交易日）及 Kenneth French 官方日频风险因子，构建横跨动量反转、特质风险、Corwin-Schultz (2012) 日频买卖价差与 Avellaneda-Lee (2010) 滚动 SVD 统计套利残差的 24 个截面因子；通过矩阵化行业中性化、秩归一化及自动化未来篡改单元测试（Zero Look-Ahead Audit），在全链路实现零前视偏差与单因子诊断百倍向量化加速。",
        f"- **泄漏防护 Walk-Forward 机器学习预测**：以经 GICS 行业中性化与 MAD 缩尾的 {ds['forward_horizon_days']} 日远期超额收益为预测目标，设计标签结束日期隔离与非重叠双周训练网格，集成 PurgedKFold + Embargo 交叉验证，在 {ds['n_retrains']} 次季度滚动重训练下系统对比 Ridge、ElasticNet、Huber、LightGBM、三随机种子 Bagging MLP 与 Rank-Ensemble 模型（集成模型样本外日频 Rank IC = {_fmt_num(ens_model['mean_oos_rank_ic'], 4)}，ICIR = {_fmt_num(ens_model['icir'], 3)}，Newey-West $t = {_fmt_num(ens_model['ic_nw_tstat'])}$）。",
        f"- **高维协方差收缩与凸二次规划组合**：采用 Ledoit-Wolf 解析收缩将 252 日滚动协方差中位条件数由 {cov['median_cond_sample']:.1f} 降至 {cov['median_cond_lw']:.1f}；基于 CVXPY (`CLARABEL`) 构建嵌入 Grinold-Kahn 信号缩放、美元/Beta/11 行业中性、L1 不交易区间换手惩罚及流动性加权二次冲击的凸优化器，并在真实持仓漂移回测下计入 5 bps 线性滑点与平方根冲击成本，取得净年化收益 {_fmt_pct(qp_row['net_cagr'])}、净夏普比率 {_fmt_num(qp_row['net_sharpe'])}、最大回撤 {_fmt_pct(qp_row['max_drawdown'])}，年化单边换手率较十分位多空组合（{_fmt_num(dec_row['ann_turnover_one_way'])}x）压降至 {_fmt_num(qp_row['ann_turnover_one_way'])}x。",
        f"- **经典多因子归因与过拟合统计学审计**：完成 Fama-French 五因子叠加动量因子（FF6）Newey-West HAC 回归，取得 {_fmt_pct(qp_ff6['alpha_ann'])} 年化净 Alpha（$t = {_fmt_num(qp_ff6['alpha_nw_tstat'])}$，$p = {qp_ff6['alpha_nw_pval']:.4f}$），实现 SPY 市场 Beta 为 {_fmt_num(qp_exp['realized_spy_beta'], 3)}；基于 {ovf['n_trials']} 个候选策略与 {ovf['cscv_n_combinations']} 种 CSCV 对称划分测得 PBO = {_fmt_pct(ovf['cscv_pbo'], 1)}，紧缩夏普比率 DSR = {_fmt_num(qp_dsr['dsr'], 3)}。",
        "",
        "---",
        "",
        "## 二、Columbia MSFE / MAFN & 华尔街量化岗位英文简历模块 (One-Page Tech/Quant Style)",
        "",
        "**Cross-Sectional Equity Alpha, Statistical Arbitrage & Convex Portfolio Engine (`alpha-research-engine`)** | Independent Quant Researcher  ",
        f"GitHub: {repo_url} | Python, NumPy, SciPy, scikit-learn, LightGBM, CVXPY, statsmodels, pytest, GitHub Actions",
        "",
        f"- **Alpha Research & Zero-Leakage Engineering**: Built an end-to-end empirical asset pricing pipeline on {ds['n_tickers']} sector-balanced S&P 500 equities ({ds['n_trading_days']} trading days, {ds['start_date']}–{ds['end_date']}) and official Kenneth French daily factors; engineered 24 cross-sectional signals (including Corwin-Schultz effective spreads and rolling truncated-SVD statistical-arbitrage residuals) verified by automated future-tampering unit tests (14 pytest tests, CI-enforced).",
        f"- **Leakage-Free Walk-Forward ML**: Trained 7 linear, robust, GBDT, and bagged neural architectures on sector-neutralized {ds['forward_horizon_days']}-day forward returns using Purged K-Fold with embargo windows, non-overlapping bi-weekly training grids, and strict `label_end_date <= retrain_date` isolation across {ds['n_retrains']} quarterly expanding-window retrains (Ensemble OOS Rank IC = {_fmt_num(ens_model['mean_oos_rank_ic'], 4)}, ICIR = {_fmt_num(ens_model['icir'], 3)}, Newey-West $t = {_fmt_num(ens_model['ic_nw_tstat'])}$).",
        f"- **Covariance Shrinkage & Transaction-Cost-Aware Convex Optimization**: Cut median rolling covariance condition number from {cov['median_cond_sample']:.1f} to {cov['median_cond_lw']:.1f} via Ledoit-Wolf shrinkage; solved a Grinold-Kahn-scaled CVXPY quadratic program enforcing dollar, beta, and 11-sector neutrality with an L1 turnover no-trade zone and liquidity-weighted quadratic market impact, achieving {_fmt_pct(qp_row['net_cagr'])} net CAGR, {_fmt_num(qp_row['net_sharpe'])} net Sharpe, and {_fmt_pct(qp_row['max_drawdown'])} max drawdown post 5 bps + sqrt market impact while slashing annualized one-way turnover from {_fmt_num(dec_row['ann_turnover_one_way'])}x to {_fmt_num(qp_row['ann_turnover_one_way'])}x.",
        f"- **Factor Attribution & Overfitting Audit**: Validated net returns via Fama-French 5+Momentum Newey-West regressions ({_fmt_pct(qp_ff6['alpha_ann'])} annualized net alpha, $t = {_fmt_num(qp_ff6['alpha_nw_tstat'])}$, realized SPY beta = {_fmt_num(qp_exp['realized_spy_beta'], 3)}) and quantified selection bias across {ovf['n_trials']} candidate trials ({ovf['cscv_n_combinations']} CSCV splits: PBO = {_fmt_pct(ovf['cscv_pbo'], 1)}, Deflated Sharpe Ratio = {_fmt_num(qp_dsr['dsr'], 3)}).",
        "",
    ]

    out_path = docs_dir / "resume_templates.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"中英文一页简历模板已生成: {out_path}")
    return out_path


if __name__ == "__main__":
    build_resume_templates(Path.cwd())
