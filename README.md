# alpha-research-engine

[![Quant Engine CI](https://github.com/Ronnie-32/alpha-research-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Ronnie-32/alpha-research-engine/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

Cross-sectional equity alpha research, leakage-free walk-forward validation, and transaction-cost-aware convex portfolio optimization across **US S&P 500 (88 stocks, 11 GICS sectors)** and **China A-share CSI 300 (56 stocks, 8 sectors)**.

这是一个基于真实股票市场行情与 Kenneth French 日频因子数据构建的多因子定量研究与对照学习项目。代码架构参考了 `cvxgrp/cvxportfolio`、`robertmartin8/PyPortfolioOpt`、`skfolio/skfolio`、`microsoft/qlib`、`Dima806/portfolio_optimization_101` 与 `stefan-jansen/machine-learning-for-trading` 的经典设计，剥离了大型框架的抽象封装层，用纯 NumPy、pandas、scikit-learn、LightGBM 与 CVXPY 保留清晰可逐行核对的金融计量与凸优化实现。

---

## 渐进式学习路径（6 篇可运行 Notebooks 与开源对照）

每篇 Notebook 均可直接读取本地缓存数据运行，并映射到对应的 GitHub 参考项目源码（完整文件级对照表见 [`docs/reference_repos.md`](docs/reference_repos.md)）：

| 编号 | Notebook | 核心内容 | 对照开源仓库 |
| --- | --- | --- | --- |
| 01 | [`01_data_and_point_in_time.ipynb`](notebooks/01_data_and_point_in_time.ipynb) | 行情清洗、厚尾分布检验与未来价格篡改零泄露审计 | `stefan-jansen/machine-learning-for-trading` |
| 02 | [`02_factors_and_ic_diagnostics.ipynb`](notebooks/02_factors_and_ic_diagnostics.ipynb) | MAD 缩尾、行业中性化、24 因子诊断与多周期 IC 衰减 | `microsoft/qlib` |
| 03 | [`03_purged_cv_and_ml_comparison.ipynb`](notebooks/03_purged_cv_and_ml_comparison.ipynb) | PurgedKFold 清理禁运可视化、Walk-Forward 与 7 类模型对比 | `skfolio/skfolio`, `landtml/quantowl` |
| 04 | [`04_covariance_shrinkage_and_cvxpy.ipynb`](notebooks/04_covariance_shrinkage_and_cvxpy.ipynb) | 协方差特征值谱、Ledoit-Wolf 收缩与 CVXPY L1 不交易区间实验 | `PyPortfolioOpt`, `cvxportfolio`, `portfolio_optimization_101` |
| 05 | [`05_backtest_attribution_and_pbo.ipynb`](notebooks/05_backtest_attribution_and_pbo.ipynb) | 交易成本敏感性、Fama-French 六因子归因、VIX 状态与 CSCV-PBO / DSR | `cvxgrp/cvxportfolio`, `skfolio/skfolio` |
| 06 | [`06_us_vs_china_a_share_study.ipynb`](notebooks/06_us_vs_china_a_share_study.ipynb) | 美股标普 500 与中国 A 股沪深 300 因子异象反转与 T+1 / 涨跌停 / 印花税实证 | `microsoft/qlib` (CSI300) |

---

## 研究流程架构

```mermaid
flowchart TB
    subgraph Data["1. Market & Factor Data"]
        US["US S&P 500 (88 stocks, 11 GICS sectors) + SPY / VIX / TNX / IRX"]
        KF["Kenneth French Daily FF5 + UMD"]
        CN["China CSI 300 (56 stocks, 8 sectors) + 510300.SS"]
    end

    subgraph Alpha["2. Cross-Sectional Factors"]
        F24["24 Factors across 6 Economic Pillars (Zero Look-Ahead)"]
        PREP["MAD Winsor + Sector Neutralize + Rank [-1, 1]"]
        DIAG["Rank IC / Fama-MacBeth / Newey-West HAC / IC Decay"]
    end

    subgraph ML["3. Leakage-Free Walk-Forward ML"]
        PKF["PurgedKFold + Embargo + label_end_date <= retrain_date"]
        MODELS["EqualWeight / Ridge / ElasticNet / Huber / LightGBM / 3-Seed MLP / Ensemble"]
    end

    subgraph Port["4. Portfolio Optimization & Market Friction"]
        USOPT["US Market-Neutral: Ledoit-Wolf Cov + CVXPY QP (L1 No-Trade Zone + Quadratic Impact)"]
        CNOPT["China CSI 300 Long-Only Enhanced: T+1 + 10%/20% Limit Filters + 5 bps Sell Stamp Duty"]
    end

    subgraph Audit["5. Attribution & Overfitting Audit"]
        FF6["FF5+UMD Newey-West Regression & VIX Regimes"]
        OVF["CSCV-PBO (924 Splits) & Deflated Sharpe Ratio (DSR)"]
    end

    US --> F24
    CN --> F24
    F24 --> PREP --> DIAG
    PREP --> PKF --> MODELS
    MODELS --> USOPT
    MODELS --> CNOPT
    USOPT --> FF6
    KF --> FF6
    USOPT --> OVF
```

---

## 核心实证结果

### 1. 美股标普 500（88 只标的，样本外 2019-01-03 至 2026-12-17，2001 交易日）

全流程采用 10 日（双周）行业中性化远期收益标签、初始 4 年训练窗口、每 63 交易日（按季度）扩展重训练、仅纳入非重叠双周独立网格及 `label_end_date <= retrain_date` 历史观测，并以 5 折 `PurgedKFold`（2% Embargo）筛选超参数。

**样本外机器学习预测对比（Newey-West HAC 调整）**

| Model | Mean OOS Rank IC | ICIR | IC NW t-stat | IC Hit Rate | OOS R² (%) | DM vs EQ t-stat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ElasticNet | 0.0257 | 0.110 | 2.01 | 53.8% | 0.066 | -2.28 |
| Ridge | 0.0225 | 0.096 | 1.71 | 53.6% | 0.059 | -2.07 |
| **Ensemble** | 0.0209 | 0.093 | 1.67 | 53.6% | — | -2.10 |
| LightGBM | 0.0128 | 0.076 | 1.48 | 52.6% | -0.503 | -2.10 |
| MLP_NN | 0.0141 | 0.073 | 1.35 | 52.7% | -0.908 | -2.00 |
| Huber | 0.0129 | 0.062 | 1.15 | 52.3% | -0.096 | -1.96 |
| EqualWeight | -0.0245 | -0.118 | -2.08 | 45.0% | — | 0.00 |

**组合构建净绩效对比（单边 5 bps 线性滑点 + 平方根市场冲击成本）**

| Strategy | Gross CAGR | Net CAGR | Net Vol | Net Sharpe | Max DD | 1W Turnover | FF6 Ann Alpha (NW-t) | PSR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Convex_QP_Ensemble** | 4.88% | 3.69% | 7.13% | 0.54 | -16.97% | 6.57x | 3.73% (1.72) | 0.939 |
| VolScaled_Ensemble | 4.58% | 2.19% | 9.29% | 0.28 | -23.90% | 14.64x | 0.46% (0.19) | 0.785 |
| Decile_Ensemble | 6.31% | 1.76% | 16.03% | 0.19 | -39.64% | 25.41x | -0.89% (-0.21) | 0.703 |
| HRP_Ensemble | 3.50% | 0.48% | 8.92% | 0.10 | -21.15% | 19.44x | -1.17% (-0.48) | 0.609 |
| Decile_EqualWeight | -11.86% | -15.21% | 13.56% | -1.15 | -74.55% | 22.83x | -13.59% (-3.35) | 0.001 |

- **协方差病态性改善**：Ledoit-Wolf 解析收缩将 252 日滚动协方差中位条件数从 **1182.0** 降至 **295.9**（极端波动期峰值由 **4491.9** 降至 **784.4**，平均收缩强度 0.077）。
- **交易成本韧性**：当单边线性滑点抬升至 **20 bps** 时，`Convex_QP_Ensemble` 仍保持 **0.27** 的年化净夏普比率（净年化 **1.67%**），其余多空组合净夏普全部转负。
- **VIX 高波动期表现**：在 `VIX >= 24` 的 418 个压力交易日中，`Convex_QP_Ensemble` 实现 **1.29** 的年化净夏普比率与 **-8.38%** 最大回撤（同期 SPY 波动率 33.30%，最大回撤 -30.44%）。
- **多重检验审计**：汇总全部 15 个候选配置与 924 种 CSCV 划分，测得回测过拟合概率 **PBO = 28.9%**（样本外相对排名 Logit 中位数 1.47），`Convex_QP_Ensemble` 紧缩夏普比率 **DSR = 0.328**。

### 2. 中国 A 股沪深 300 实证对照（56 只标的，样本外 2021-01-14 至 2026-12-17，1435 交易日）

将同一套 24 因子库迁移至沪深 300 覆盖 8 大主要行业的 56 只高流动性代表股（基准为华泰柏瑞沪深 300 ETF `510300.SS`），并按 A 股真实交易规则模拟 **T+1 持有期、主板 10% / 创业板 20% 涨跌停封板拦截（涨停禁买、跌停禁卖）以及卖出端单边 5 bps 印花税**。

- **因子方向镜像反转**：在卖空约束更强、散户交易占比更高的中国 A 股市场，低波动与彩票效应因子全面翻正，印证了 Stambaugh, Yu & Yuan (2015) 的套利不对称机制：`high_52w_ratio` ICIR 从美股 `-0.058` 跃升至 A 股 `+0.149`（差值 `+0.207`），`parkinson_vol_21d` 从 `-0.129` 翻转至 `+0.096`（差值 `+0.225`），`ivol_63d` 从 `-0.098` 翻转至 `+0.098`（差值 `+0.196`）；而微观结构价差因子 `corwin_schultz_spread_21d` 则从美股 `+0.164` 反转为 `-0.123`。
- **风格切换与纯多头指数增强**：由于 2016–2020 训练期处于核心资产成长牛市，而 2021–2026 切换至低波动高股息风格，零参数先验 `EqualWeight` 保持正向样本外 Rank IC（`+0.0285`，ICIR `0.130`，胜率 `55.9%`），在含涨跌停拦截与印花税的沪深 300 行业中性增强组合中取得 **+3.43%/年** 净超额收益与 **0.36** 信息比率（净年化 `+0.10%` 对比基准 `-3.69%`，年化单边换手 `3.50x`，拦截涨停 6 次、跌停 5 次）。

| A-Share Enhanced Strategy | Net CAGR | Bench CAGR (`510300.SS`) | Excess Ann Ret | Tracking Error | Info Ratio | 1W Turnover | Limit-Up / Down Blocked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CSI300_Enhanced_EqualWeight** | 0.10% | -3.69% | 3.43% | 9.43% | 0.36 | 3.50x | 6 / 5 |
| CSI300_Enhanced_Ridge | -0.94% | -3.69% | 2.58% | 8.88% | 0.29 | 3.33x | 11 / 10 |
| CSI300_Enhanced_ElasticNet | -0.94% | -3.69% | 2.57% | 8.89% | 0.29 | 3.30x | 9 / 10 |
| CSI300_Enhanced_Ensemble | -0.95% | -3.69% | 2.56% | 8.90% | 0.29 | 3.42x | 10 / 8 |

---

## 核心图表预览

| 美股净值与动态回撤 | 交易成本敏感性与协方差收缩 |
| :---: | :---: |
| ![Portfolio Performance](results/figures/fig3_portfolio_performance.png) | ![Cost and Covariance](results/figures/fig4_cost_and_covariance.png) |

| FF6 因子归因与 VIX 分状态夏普 | 中美双市场 24 因子 ICIR 对照与沪深 300 增强 |
| :---: | :---: |
| ![FF6 Attribution](results/figures/fig5_ff6_attribution_and_regimes.png) | ![US vs China Comparison](results/figures/fig7_us_vs_cn_comparison.png) |

完整 7 组矢量图（PDF 与 300 DPI PNG）保存在 [`results/figures/`](results/figures/)，原始实证统计表保存在 [`results/tables/`](results/tables/)。

---

## 仓库目录结构

```text
alpha-research-engine/
├── .github/workflows/ci.yml           # GitHub Actions CI（ruff 代码检查 + 16 项 pytest 测试）
├── configs/experiment_config.yaml     # 实验超参数、调仓频率与风控约束配置
├── notebooks/                         # 01-06 渐进式可运行对照学习 Notebooks
├── src/alpha_engine/
│   ├── data/                          # 美股 11 行业标的池、A 股沪深 300 标的池、Yahoo/Ken French 读取器
│   ├── factors/                       # 24 截面 Alpha 因子、矩阵化行业中性化预处理与单因子诊断
│   ├── validation/                    # PurgedKFold、CPCV、PSR、DSR、CSCV-PBO 与 Diebold-Mariano 检验
│   ├── models/                        # 零泄露 Walk-Forward 训练与样本外评估
│   ├── portfolio/                     # Ledoit-Wolf 收缩、HRP、CVXPY 凸优化、漂移回测器与 A 股交易规则
│   ├── analytics/                     # 绩效指标、FF6 HAC 归因与 VIX / 历史周期压力测试
│   ├── visualization/                 # 出版级矢量图表绘制模块
│   └── pipeline.py                    # 美股端到端实证编排器
├── scripts/
│   ├── run_full_research.py           # 复现全部美股实证表与图 1-6
│   ├── run_china_a_share.py           # 复现中国 A 股沪深 300 对照实验与图 7
│   ├── run_notebooks.py               # 批量执行全部 6 篇 Notebooks 并更新输出
│   └── build_word_report.py           # 生成规范学术排版 Word 论文报告
├── tests/                             # 16 项单元测试（含未来价格篡改、PurgedKFold、凸优化与 A 股涨跌停测试）
├── docs/
│   ├── research_report.md             # 完整实证研究报告（Markdown）
│   ├── quant_research_report.docx     # 学术排版 Word 研究报告（宋体/黑体/Times New Roman，纯黑三线表）
│   ├── mathematical_foundations.md    # 核心数学推导（Corwin-Schultz、Ledoit-Wolf、KKT 不交易区间、DSR）
│   └── reference_repos.md             # 开源量化仓库逐文件对照阅读指南
└── results/
    ├── tables/                        # 美股与 A 股全部 CSV / JSON 实证结果
    └── figures/                       # 7 组可编辑 PDF 矢量图与 300 DPI PNG
```

---

## 快速复现

```bash
# 1. 创建并激活独立 Python 虚拟环境
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. 安装包与开发/Notebook 依赖
pip install -e ".[dev,notebooks]"

# 3. 运行静态检查与全部 16 项自动化测试（含前视偏差篡改测试与 A 股涨跌停测试）
ruff check src tests scripts
pytest

# 4. 复现美股标普 500 端到端实证（自动下载并缓存真实行情与 Ken French 因子）
python -u scripts/run_full_research.py

# 5. 复现中国 A 股沪深 300 实证对比与图 7
python -u scripts/run_china_a_share.py

# 6. 生成规范排版 Word 报告
python -u scripts/build_word_report.py
```

---

## 已知局限性与数据边界

1. **静态成分股幸存者偏差**：公开 Yahoo Finance 数据仅包含当前上市成分股，在纯多头绝对收益层面存在幸存者偏差。在严格行业中性与美元中性的美股多空组合中，多空两端共享同一股票池使偏差部分抵消；严谨实盘研究仍需迁移至 WRDS CRSP / Compustat 或米筐 / 聚宽 Point-in-Time 历史动态成分股数据。
2. **借券成本与日内微观执行**：美股回测计入了线性滑点与成交额平方根市场冲击，未引入个股时变融券费率（Hard-to-Borrow Fee）；A 股回测严格模拟了 T+1、涨跌停封板拦截与单边印花税，未细分日内分笔成交量占比（POV）与跌停开板瞬时成交概率。
3. **单一量价维度的 DSR 边界**：在 88 只高流动性大盘蓝筹股的 8 年样本外区间上，面对 15 次候选试验，单一量价因子的 `DSR = 0.328` 客观提示多重检验下的统计门槛压力，进一步提升需要扩大标的广度并引入基本面、分析师预期或另类数据正交信号。

---

## 参考文献

- Avellaneda, M., & Lee, J. H. (2010). Statistical arbitrage in the US equities market. *Quantitative Finance*, 10(7), 761–782.
- Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting, and non-normality. *Journal of Portfolio Management*, 40(5), 94–107.
- Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2017). The probability of backtest overfitting. *Journal of Computational Finance*, 20(4), 39–69.
- Boyd, S., Busseti, E., Diamond, S., Kahn, R. N., Koh, K., Nystrup, P., & Speth, J. (2017). Multi-period trading via convex optimization. *Foundations and Trends in Optimization*, 3(1), 1–76.
- Corwin, S. A., & Schultz, P. (2012). A simple way to estimate bid-ask spreads from daily high and low prices. *Journal of Finance*, 67(2), 719–760.
- DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? *Review of Financial Studies*, 22(5), 1915–1953.
- Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics*, 116(1), 1–22.
- Gârleanu, N., & Pedersen, L. H. (2013). Dynamic trading with predictable returns and transaction costs. *Journal of Finance*, 68(6), 2309–2340.
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.
- Kozak, S., Nagel, S., & Santosh, S. (2020). Shrinking the cross-section. *Journal of Financial Economics*, 135(2), 271–292.
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
- Liu, J., Stambaugh, R. F., & Yuan, Y. (2019). Size and value in China. *Journal of Financial Economics*, 134(1), 48–69.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. John Wiley & Sons.
- Stambaugh, R. F., Yu, J., & Yuan, Y. (2015). Arbitrage asymmetry and the idiosyncratic volatility puzzle. *Journal of Finance*, 70(5), 1903–1948.
