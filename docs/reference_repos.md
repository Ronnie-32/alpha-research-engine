# 开源量化项目对照阅读指南

写这个仓库的主要目的之一，是把几个在 GitHub 上口碑很好的开源量化项目拆开来对照着学。直接去啃 `qlib` 或 `skfolio` 这种大型框架很容易陷进各种抽象基类和工厂模式里，反倒看不清背后的金融直觉和数学公式。这里把本项目里的每一块代码和 Notebook，都对应到原仓库最值得先读的几个具体文件，方便两边开着编辑器对照看。

## 模块与原仓库文件对照表

| 本项目模块 | 对应学习 Notebook | 参考 GitHub 项目 | 建议优先阅读的原仓库文件 | 对照学习重点 |
| --- | --- | --- | --- | --- |
| 数据清洗与点时控制 `src/alpha_engine/data/` | `notebooks/01_data_and_point_in_time.ipynb` | [stefan-jansen/machine-learning-for-trading](https://github.com/stefan-jansen/machine-learning-for-trading) | `02_financial_data_universe/` | 行情复权、交易日历处理、缺失值前向填充边界、幸存者偏差与前视偏差排查 |
| 24 因子构造与截面预处理 `src/alpha_engine/factors/` | `notebooks/02_factors_and_ic_diagnostics.ipynb` | [microsoft/qlib](https://github.com/microsoft/qlib) <br> [stefan-jansen/machine-learning-for-trading](https://github.com/stefan-jansen/machine-learning-for-trading) | `qlib/contrib/data/handler.py` <br> `qlib/contrib/data/processor.py` <br> `08_financial_features/` | `qlib` 如何把 `DropnaLabel`、`CSZScoreNorm`、`CSRankNorm` 做成可组合处理器；对比本仓库用矩阵乘法做行业中性化的精简实现 |
| 清理交叉验证与过拟合检验 `src/alpha_engine/validation/` | `notebooks/03_purged_cv_and_ml_comparison.ipynb` <br> `notebooks/05_backtest_attribution_and_pbo.ipynb` | [skfolio/skfolio](https://github.com/skfolio/skfolio) <br> [landtml/quantowl](https://github.com/landtml/quantowl) | `src/skfolio/model_selection/_combinatorial.py` <br> `src/skfolio/model_selection/_walk_forward.py` | 金融多日标签重叠时的 Purging 与 Embargo 边界条件；CSCV 组合切分与 PBO 计算逻辑 |
| 协方差收缩与 HRP `src/alpha_engine/portfolio/covariance.py` <br> `optimizers.py` | `notebooks/04_covariance_shrinkage_and_cvxpy.ipynb` | [robertmartin8/PyPortfolioOpt](https://github.com/robertmartin8/PyPortfolioOpt) <br> [Dima806/portfolio_optimization_101](https://github.com/Dima806/portfolio_optimization_101) | `pypfopt/risk_models.py` <br> `pypfopt/hierarchical_portfolio.py` <br> `notebooks/03_the_instability.ipynb` <br> `notebooks/05_the_fixes.ipynb` | 样本协方差特征值发散为何毁掉均值方差权重；Ledoit-Wolf 收缩如何压低条件数；HRP 层次聚类与递归二分如何避开矩阵求逆 |
| 交易成本感知凸优化与回测 `src/alpha_engine/portfolio/optimizers.py` <br> `backtester.py` | `notebooks/04_covariance_shrinkage_and_cvxpy.ipynb` <br> `notebooks/05_backtest_attribution_and_pbo.ipynb` | [cvxgrp/cvxportfolio](https://github.com/cvxgrp/cvxportfolio) | `cvxportfolio/policies.py` <br> `cvxportfolio/costs.py` <br> `cvxportfolio/risks.py` <br> `cvxportfolio/simulator.py` | Stephen Boyd 团队如何用 CVXPY 表达单期与多期交易优化、L1 线性滑点、二次/3/2 次冲击成本，以及 `simulator.py` 如何追踪真实持仓漂移 |
| 中国 A 股 CSI 300 拓展 `src/alpha_engine/data/china_a_share.py` <br> `portfolio/a_share_rules.py` | `notebooks/06_us_vs_china_a_share_study.ipynb` | [microsoft/qlib](https://github.com/microsoft/qlib) | `qlib/contrib/data/handler.py` (CSI300 配置) | A 股 T+1、涨跌停一字板不可交易约束、卖出端单边印花税，以及中美大盘股因子溢价方向差异 |

## 推荐阅读顺序

1. **先跑通 6 篇 Notebooks**：按 `01` 到 `06` 的顺序跑一遍，每个 Notebook 只需要 5 至 15 秒即可在本地缓存数据上复现图表，重点观察中间表格和图形的变化，弄明白“为什么这样做”比背代码重要。
2. **再看本仓库精简源码**：本仓库 `src/alpha_engine/` 里的每个模块通常只有 70 至 250 行纯 NumPy / pandas / CVXPY 代码，几乎没有复杂继承关系，适合逐行对照公式读懂。
3. **最后跳去读原仓库工业实现**：
   - 想看更完整的因子算子与数据管道，看 `microsoft/qlib` 的 `qlib/contrib/data/handler.py` 和 `processor.py`；
   - 想把单期凸优化拓展到多期动态规划，看 `cvxgrp/cvxportfolio` 的 `policies.py` 中 `MultiPeriodOptimization`；
   - 想把验证框架接入更多风险度量（CVaR、CDaR、Entropic Risk），看 `skfolio/skfolio` 的 `src/skfolio/optimization/` 和 `src/skfolio/measures/`。
