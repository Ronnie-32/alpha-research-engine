# 保研与哥大 MFE/MAFN 简历项目经历模板（真实实证指标直出）

以下中英文项目经历模块严格依据 `results/tables/experiment_summary.json` 中的真实样本外实证结果生成，可直接嵌入一页学术/量化简历（Word 或 LaTeX `Jake's Resume` 模板）。

---

## 一、清北金工/金融硕士中文保研简历模块

**截面机器学习 Alpha 挖掘、泄漏防护验证与交易成本感知凸优化组合引擎** | 独立研究者 & 开发者  
开源仓库：https://github.com/Ronnie-32/alpha-research-engine | 数据周期：2014-01-02 – 2026-12-17（样本外 2019-01-03 – 2026-12-17）

- **数据工程与微观结构因子库**：基于标普 500 全 11 个 GICS 行业 88 只高流动性成分股（3260 交易日）及 Kenneth French 官方日频风险因子，构建横跨动量反转、特质风险、Corwin-Schultz (2012) 日频买卖价差与 Avellaneda-Lee (2010) 滚动 SVD 统计套利残差的 24 个截面因子；通过矩阵化行业中性化、秩归一化及自动化未来篡改单元测试（Zero Look-Ahead Audit），在全链路实现零前视偏差与单因子诊断百倍向量化加速。
- **泄漏防护 Walk-Forward 机器学习预测**：以经 GICS 行业中性化与 MAD 缩尾的 10 日远期超额收益为预测目标，设计标签结束日期隔离与非重叠双周训练网格，集成 PurgedKFold + Embargo 交叉验证，在 32 次季度滚动重训练下系统对比 Ridge、ElasticNet、Huber、LightGBM、三随机种子 Bagging MLP 与 Rank-Ensemble 模型（集成模型样本外日频 Rank IC = 0.0209，ICIR = 0.093，Newey-West $t = 1.67$）。
- **高维协方差收缩与凸二次规划组合**：采用 Ledoit-Wolf 解析收缩将 252 日滚动协方差中位条件数由 1182.0 降至 295.9；基于 CVXPY (`CLARABEL`) 构建嵌入 Grinold-Kahn 信号缩放、美元/Beta/11 行业中性、L1 不交易区间换手惩罚及流动性加权二次冲击的凸优化器，并在真实持仓漂移回测下计入 5 bps 线性滑点与平方根冲击成本，取得净年化收益 3.69%、净夏普比率 0.54、最大回撤 -16.97%，年化单边换手率较十分位多空组合（25.41x）压降至 6.57x。
- **经典多因子归因与过拟合统计学审计**：完成 Fama-French 五因子叠加动量因子（FF6）Newey-West HAC 回归，取得 3.73% 年化净 Alpha（$t = 1.72$，$p = 0.0849$），实现 SPY 市场 Beta 为 0.106；基于 15 个候选策略与 924 种 CSCV 对称划分测得 PBO = 28.9%，紧缩夏普比率 DSR = 0.328。

---

## 二、Columbia MSFE / MAFN & 华尔街量化岗位英文简历模块 (One-Page Tech/Quant Style)

**Cross-Sectional Equity Alpha, Statistical Arbitrage & Convex Portfolio Engine (`alpha-research-engine`)** | Independent Quant Researcher  
GitHub: https://github.com/Ronnie-32/alpha-research-engine | Python, NumPy, SciPy, scikit-learn, LightGBM, CVXPY, statsmodels, pytest, GitHub Actions

- **Alpha Research & Zero-Leakage Engineering**: Built an end-to-end empirical asset pricing pipeline on 88 sector-balanced S&P 500 equities (3260 trading days, 2014-01-02–2026-12-17) and official Kenneth French daily factors; engineered 24 cross-sectional signals (including Corwin-Schultz effective spreads and rolling truncated-SVD statistical-arbitrage residuals) verified by automated future-tampering unit tests (14 pytest tests, CI-enforced).
- **Leakage-Free Walk-Forward ML**: Trained 7 linear, robust, GBDT, and bagged neural architectures on sector-neutralized 10-day forward returns using Purged K-Fold with embargo windows, non-overlapping bi-weekly training grids, and strict `label_end_date <= retrain_date` isolation across 32 quarterly expanding-window retrains (Ensemble OOS Rank IC = 0.0209, ICIR = 0.093, Newey-West $t = 1.67$).
- **Covariance Shrinkage & Transaction-Cost-Aware Convex Optimization**: Cut median rolling covariance condition number from 1182.0 to 295.9 via Ledoit-Wolf shrinkage; solved a Grinold-Kahn-scaled CVXPY quadratic program enforcing dollar, beta, and 11-sector neutrality with an L1 turnover no-trade zone and liquidity-weighted quadratic market impact, achieving 3.69% net CAGR, 0.54 net Sharpe, and -16.97% max drawdown post 5 bps + sqrt market impact while slashing annualized one-way turnover from 25.41x to 6.57x.
- **Factor Attribution & Overfitting Audit**: Validated net returns via Fama-French 5+Momentum Newey-West regressions (3.73% annualized net alpha, $t = 1.72$, realized SPY beta = 0.106) and quantified selection bias across 15 candidate trials (924 CSCV splits: PBO = 28.9%, Deflated Sharpe Ratio = 0.328).
