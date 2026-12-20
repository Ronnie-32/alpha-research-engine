# 截面机器学习 Alpha 挖掘、泄漏防护交叉验证与交易成本感知凸优化组合实证研究

**Empirical Cross-Sectional Alpha Discovery, Leakage-Free Validation, and Transaction-Cost-Aware Convex Portfolio Optimization**

## 摘要

本研究基于 **2014-01-02 至 2026-12-17** 期间标普 500 指数覆盖全部 11 个 GICS 行业的 **88 只高流动性核心成分股**（3260 个交易日）真实日频行情数据与 Kenneth French 官方日频六因子数据，以及 **2016-01-04 至 2026-12-17** 期间中国 A 股沪深 300 覆盖 8 大主要行业的 **56 只代表成分股**（2659 个交易日）与华泰柏瑞沪深 300 ETF（`510300.SS`），在统一的零泄露定量研究框架 `alpha-research-engine` 下开展双市场实证检验。在严格零前视偏差与标签结束日隔离（`PurgedKFold` 叠加非重叠远期收益训练网格）约束下，于美股 **2019-01-03 至 2026-12-17** 样本外期间（2001 个交易日，32 次季度滚动重训练）完成 24 个跨维度因子诊断、7 类机器学习模型竞赛、Ledoit-Wolf 收缩协方差估计（中位条件数由 **1182.0** 压降至 **295.9**）、CVXPY 交易成本感知凸二次规划组合优化、Fama-French 六因子归因及基于 15 个候选配置的 CSCV-PBO 与 Deflated Sharpe Ratio 过拟合审计。

在计入单边 5 bps 线性滑点与平方根市场冲击成本后，美股核心策略 `Convex_QP_Ensemble` 实现净年化收益 **3.69%**、净年化波动率 **7.13%**、净夏普比率 **0.54**、最大回撤 **-16.97%**，年化单边换手率由传统十分位多空组合的 **25.41x** 降至 **6.57x**。Fama-French 六因子回归取得 **3.73%** 年化净 Alpha（Newey-West HAC $t = 1.72$，$p = 0.0849$），实现 SPY 市场 Beta 为 **0.106**；基于 924 种 CSCV 划分的回测过拟合概率 **PBO = 28.9%**，紧缩夏普比率 **DSR = 0.328**。在跨市场对照中，同一 24 因子库迁移至卖空受限的中国 A 股沪深 300 后，低波动与彩票效应因子全面由负转正（如 `high_52w_ratio`、`parkinson_vol_21d` 与 `ivol_63d` 的 ICIR 分别提升 `+0.207`、`+0.225` 与 `+0.196`）；在纳入 T+1、主板 10% / 创业板 20% 涨跌停拦截与卖出单边 5 bps 印花税后，沪深 300 行业中性纯多头增强策略在 2021–2026 样本外取得最高 **+3.43%/年** 净超额收益与 **0.36** 信息比率。

---

## 1. 系统架构与点时零泄露协议

```mermaid
flowchart LR
    A["US S&P 500 (88) + Ken French FF6 & CN CSI 300 (56)"] --> B["24 Cross-Sectional Alpha Factors (Zero Look-Ahead)"]
    B --> C["MAD Winsor + Sector Neutralize + Rank [-1, 1]"]
    C --> D["Walk-Forward ML Horse Race (PurgedKFold + Non-Overlapping Labels)"]
    D --> E["Ledoit-Wolf Shrinkage Cov + Vasicek Beta"]
    E --> F["US CVXPY Convex QP / CN T+1 Limit-Rule Enhanced Index"]
    F --> G["T->T+1 Drift Backtester + Realistic Transaction Costs"]
    G --> H["FF6 HAC Attribution + VIX Regimes + CSCV-PBO & DSR Audit"]
```

核心数学推导见 [mathematical_foundations.md](mathematical_foundations.md)；开源量化项目逐文件对照阅读说明见 [reference_repos.md](reference_repos.md)。

---

## 2. 24 因子横截面诊断与美股大盘蓝筹波动率实证

| 因子名称 | 经济维度 | 文献出处 | Mean IC | ICIR | IC NW-t | FM NW-t | Q5-Q1 年化 | 5日自相关 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `corwin_schultz_spread_21d` | Liquidity & Microstructure | Corwin & Schultz (2012, JF) | 0.0197 | 0.164 | 3.73 | 3.88 | 8.53% | 0.83 |
| `pv_corr_21d` | Liquidity & Microstructure | Kakushadze (2016, 101 Formulaic Alphas) | 0.0096 | 0.085 | 2.09 | 1.11 | 1.24% | 0.62 |
| `pca_residual_rev_21d` | Statistical Arbitrage | Avellaneda & Lee (2010, QF) | 0.0089 | 0.079 | 1.87 | 1.72 | 3.64% | 0.71 |
| `rev_5d` | Momentum & Reversal | Lehmann (1990, QJE) | 0.0109 | 0.078 | 2.34 | 1.49 | 4.59% | -0.02 |
| `ou_zscore_21d` | Statistical Arbitrage | Avellaneda & Lee (2010, QF) | 0.0093 | 0.065 | 1.70 | 1.64 | 5.23% | 0.45 |
| `amihud_illiq_21d` | Liquidity & Microstructure | Amihud (2002, JFM) | 0.0077 | 0.064 | 1.40 | 1.45 | 2.34% | 0.98 |
| `dollar_vol_shock_21d` | Liquidity & Microstructure | Gervais, Kaniel & Mingelgrin (2001, JF) | 0.0061 | 0.058 | 1.53 | 0.36 | -2.56% | 0.38 |
| `sector_rel_rev_10d` | Statistical Arbitrage | Lo & MacKinlay (1990, RFS) | 0.0077 | 0.054 | 1.40 | 0.58 | 3.69% | 0.45 |
| `rev_21d` | Momentum & Reversal | Jegadeesh (1990, JF) | 0.0064 | 0.044 | 1.05 | 0.45 | 3.33% | 0.71 |
| `skew_63d` | Range & Higher Moments | Amaya et al. (2015, JFE) | 0.0048 | 0.044 | 1.00 | 0.93 | 1.57% | 0.89 |
| `mom_12_1` | Momentum & Reversal | Jegadeesh & Titman (1993, JF) | 0.0072 | 0.042 | 0.91 | 0.32 | 2.62% | 0.97 |
| `overnight_minus_intraday_21d` | Liquidity & Microstructure | Lou, Polk & Skouras (2019, JFE) | 0.0047 | 0.037 | 0.87 | 0.43 | 5.78% | 0.75 |
| `mom_6_1` | Momentum & Reversal | Jegadeesh & Titman (1993, JF) | 0.0038 | 0.023 | 0.51 | 0.14 | 0.53% | 0.93 |
| `idio_mom_6m` | Idiosyncratic Risk | Blitz, Huij & Martens (2011, JEF) | 0.0025 | 0.019 | 0.41 | 0.27 | 1.30% | 0.86 |
| `sector_rel_mom_63d` | Statistical Arbitrage | Moskowitz & Grinblatt (1999, JF) | -0.0077 | -0.049 | -1.09 | -0.98 | -5.14% | 0.90 |
| `high_52w_ratio` | Momentum & Reversal | George & Hwang (2004, JF) | -0.0098 | -0.058 | -1.25 | -2.14 | -10.29% | 0.92 |
| `max_ret_21d` | Range & Higher Moments | Bali, Cakici & Whitelaw (2011, JFE) | -0.0117 | -0.086 | -1.95 | -3.20 | -8.51% | 0.78 |
| `ivol_21d` | Idiosyncratic Risk | Ang et al. (2006, JF) | -0.0123 | -0.095 | -2.15 | -3.40 | -10.37% | 0.85 |
| `ivol_63d` | Idiosyncratic Risk | Ang et al. (2006, JF) | -0.0137 | -0.098 | -2.15 | -3.29 | -9.51% | 0.97 |
| `downside_beta_126d` | Systematic Risk | Ang, Chen & Xing (2006, RFS) | -0.0186 | -0.105 | -2.28 | -2.43 | -9.76% | 0.97 |
| `downside_vol_63d` | Idiosyncratic Risk | Ang, Chen & Xing (2006, RFS) | -0.0208 | -0.127 | -2.79 | -3.57 | -11.23% | 0.96 |
| `garman_klass_vol_21d` | Range & Higher Moments | Garman & Klass (1980, JB) | -0.0204 | -0.127 | -2.79 | -3.54 | -10.49% | 0.94 |
| `parkinson_vol_21d` | Range & Higher Moments | Parkinson (1980, JB) | -0.0205 | -0.129 | -2.84 | -3.68 | -11.53% | 0.93 |
| `bab_beta_126d` | Systematic Risk | Frazzini & Pedersen (2014, JFE) | -0.0272 | -0.138 | -3.01 | -3.16 | -10.47% | 0.99 |

![Factor Diagnostics](../results/figures/fig1_factor_diagnostics.png)

微观结构买卖价差因子 `corwin_schultz_spread_21d`（ICIR = 0.164，Newey-West $t = 3.73$）、5 日短期反转 `rev_5d` 及 Avellaneda-Lee 滚动 SVD 统计套利残差 `pca_residual_rev_21d` 呈现显著正向横截面预测效力；经典文献中的低波动与低 Beta 因子（如 `bab_beta_126d`，Newey-West $t = -3.01$）在 2014–2026 超高流动性标普 500 蓝筹池内呈现显著负向 IC，与 Stambaugh, Yu & Yuan (2015, *Journal of Finance*) 关于套利不对称与卖空约束驱动特质波动率异象的机制相一致。

---

## 3. 样本外机器学习模型竞赛（Walk-Forward + PurgedKFold）

| 模型 | Mean OOS IC | ICIR | IC NW-t | IC 胜率 | OOS R²(%) | DM vs EQ t | 信号 5日自相关 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ElasticNet | 0.0257 | 0.110 | 2.01 | 53.8% | 0.066 | -2.28 | 0.65 |
| Ridge | 0.0225 | 0.096 | 1.71 | 53.6% | 0.059 | -2.07 | 0.79 |
| **Ensemble** | 0.0209 | 0.093 | 1.67 | 53.6% | — | -2.10 | 0.68 |
| LightGBM | 0.0128 | 0.076 | 1.48 | 52.6% | -0.503 | -2.10 | 0.57 |
| MLP_NN | 0.0141 | 0.073 | 1.35 | 52.7% | -0.908 | -2.00 | 0.66 |
| Huber | 0.0129 | 0.062 | 1.15 | 52.3% | -0.096 | -1.96 | 0.56 |
| EqualWeight | -0.0245 | -0.118 | -2.08 | 45.0% | — | 0.00 | 0.82 |

![ML Horse Race](../results/figures/fig2_ml_horse_race.png)

零参数静态基准 `EqualWeight` 样本外 Rank IC 为 **-0.0245**（ICIR = -0.118），全部 6 类监督模型在 Diebold-Mariano 排序损失检验上显著优于 `EqualWeight`（$p \le 0.05$）。样本外表现最佳的 **ElasticNet** 实现 **0.0257** 的平均 Rank IC（ICIR = 0.110，Newey-West $t = 2.01$，相对 `EqualWeight` 的 DM $t = -2.28$，$p = 0.0224$），且 `ElasticNet` 与 `Ridge` 是仅有的两类取得正样本外 $R^2_{\text{OOS}}$ 的模型，呼应了 Kozak, Nagel & Santosh (2020, *JFE*) 关于低信噪比横截面收益呈现稠密因子结构、强 L2 收缩泛化更稳健的实证结论。

---

## 4. 组合构建、协方差收缩与交易成本敏感性实证

### 4.1 核心策略样本外净绩效对比（单边 5 bps 线性滑点 + 平方根市场冲击）

| 策略名称 | 毛年化 | 净年化 | 年化波动 | 净夏普 | 索提诺 | 最大回撤 | Calmar | 年化单边换手 | PSR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Convex_QP_Ensemble** | 4.88% | 3.69% | 7.13% | 0.54 | 0.58 | -16.97% | 0.22 | 6.57x | 0.939 |
| VolScaled_Ensemble | 4.58% | 2.19% | 9.29% | 0.28 | 0.28 | -23.90% | 0.09 | 14.64x | 0.785 |
| Decile_Ensemble | 6.31% | 1.76% | 16.03% | 0.19 | 0.19 | -39.64% | 0.04 | 25.41x | 0.703 |
| HRP_Ensemble | 3.50% | 0.48% | 8.92% | 0.10 | 0.10 | -21.15% | 0.02 | 19.44x | 0.609 |
| Decile_EqualWeight | -11.86% | -15.21% | 13.56% | -1.15 | -1.10 | -74.55% | -0.20 | 22.83x | 0.001 |

![Portfolio Performance](../results/figures/fig3_portfolio_performance.png)

### 4.2 交易成本敏感性与 Ledoit-Wolf 协方差条件数审计

| 策略名称 | 0 bps | 5 bps | 10 bps | 20 bps |
| --- | ---: | ---: | ---: | ---: |
| Convex_QP_Ensemble | 0.64 | 0.54 | 0.45 | 0.27 |
| Decile_Ensemble | 0.35 | 0.19 | 0.03 | -0.28 |
| Decile_EqualWeight | -0.98 | -1.15 | -1.31 | -1.64 |
| HRP_Ensemble | 0.32 | 0.10 | -0.12 | -0.55 |
| VolScaled_Ensemble | 0.44 | 0.28 | 0.12 | -0.19 |

- 样本协方差滚动中位条件数：**1182.0**（峰值 **4491.9**）
- Ledoit-Wolf 解析收缩滚动中位条件数：**295.9**（峰值 **784.4**），平均最优收缩强度 $\bar{\delta} = 0.077$

![Cost and Covariance](../results/figures/fig4_cost_and_covariance.png)

---

## 5. Fama-French 六因子归因、中性约束审计与分状态压力测试

### 5.1 Fama-French 五因子叠加动量因子（FF6）归因回归

| 策略 | 年化 Alpha | Alpha t | p 值 | IR | Mkt-RF | SMB | HML | RMW | CMA | UMD | R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Convex_QP_Ensemble | 3.73% | 1.72 | 0.0849 | 0.58 | 0.073 | 0.096 | 0.031 | -0.094 | -0.045 | -0.048 | 0.173 |
| HRP_Ensemble | -1.17% | -0.48 | 0.6335 | -0.16 | 0.194 | 0.079 | 0.049 | -0.146 | -0.131 | -0.014 | 0.348 |
| VolScaled_Ensemble | 0.46% | 0.19 | 0.8523 | 0.06 | 0.198 | 0.079 | 0.067 | -0.181 | -0.156 | -0.017 | 0.373 |
| Decile_Ensemble | -0.89% | -0.21 | 0.8356 | -0.07 | 0.348 | 0.125 | 0.154 | -0.346 | -0.280 | -0.010 | 0.384 |
| Decile_EqualWeight | -13.59% | -3.35 | 0.0008 | -1.22 | -0.200 | -0.054 | -0.153 | 0.208 | 0.350 | 0.166 | 0.320 |

### 5.2 风控中性约束与实际市场风险暴露审计

| 策略 | 最大净敞口 | 最大行业暴露 | 均值行业暴露 | 最大单票权重 | 实现 SPY Beta | 与 SPY 相关 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Convex_QP_Ensemble | 5.37% | 4.17% | 1.69% | 6.23% | 0.106 | 0.287 |
| HRP_Ensemble | 6.07% | 23.56% | 4.01% | 5.99% | 0.240 | 0.521 |
| VolScaled_Ensemble | 6.98% | 14.60% | 2.95% | 3.75% | 0.254 | 0.530 |
| Decile_Ensemble | 10.76% | 22.19% | 4.48% | 8.73% | 0.442 | 0.534 |
| Decile_EqualWeight | 9.44% | 23.53% | 4.65% | 10.38% | -0.281 | -0.402 |

### 5.3 VIX 波动率分状态与历史宏观周期年化夏普比率

| 策略 | Low Vol (VIX < 16) | Normal (16 <= VIX < 24) | Stress (VIX >= 24) |
| --- | ---: | ---: | ---: |
| Convex_QP_Ensemble | -0.27 | 0.59 | 1.29 |
| Decile_Ensemble | -1.08 | 0.17 | 1.23 |
| Decile_EqualWeight | -1.02 | -1.40 | -0.90 |
| HRP_Ensemble | -0.08 | -0.40 | 0.98 |
| SPY_Benchmark | 1.23 | 0.69 | 1.11 |
| VolScaled_Ensemble | -0.58 | 0.10 | 1.23 |

| 策略 | 2018-2019 Late Cycle | 2020 COVID Shock | 2021 Liquidity Expansion | 2022 Rate-Hike Bear | 2023-2026 AI Cycle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Convex_QP_Ensemble | -1.71 | 1.05 | 0.08 | 0.70 | 0.86 |
| Decile_Ensemble | -2.57 | 0.12 | 0.67 | -0.15 | 0.57 |
| Decile_EqualWeight | -1.39 | -0.73 | -1.42 | -0.69 | -1.36 |
| HRP_Ensemble | -2.03 | 0.28 | -0.40 | -0.64 | 0.66 |
| SPY_Benchmark | 2.23 | 0.67 | 2.01 | -0.71 | 1.19 |
| VolScaled_Ensemble | -2.74 | 0.44 | 0.28 | -0.23 | 0.75 |

![FF6 and Regimes](../results/figures/fig5_ff6_attribution_and_regimes.png)

---

## 6. 多重假设检验与回测过拟合统计学审计（CSCV-PBO & DSR）

- 候选策略试验总数：**15**（涵盖 7 类信号模型与多组合构建范式）
- CSCV 对称组合划分总数：**924**（12 等长子期）
- 回测过拟合概率 **PBO = 28.9%**，样本外相对排名 Logit 中位数 = **1.47**，样本外负收益概率 = **21.4%**

| 候选试验配置 | 观测净夏普 | 零假设期望最大 SR* | Deflated Sharpe Ratio (DSR) |
| --- | ---: | ---: | ---: |
| Convex_QP_Ensemble | 0.54 | 0.70 | 0.328 |
| Decile_ElasticNet | 0.34 | 0.70 | 0.157 |
| VolScaled_MLP_NN | 0.34 | 0.70 | 0.156 |
| VolScaled_Ridge | 0.33 | 0.70 | 0.145 |
| VolScaled_Ensemble | 0.28 | 0.70 | 0.117 |
| Decile_Ridge | 0.27 | 0.70 | 0.112 |
| VolScaled_ElasticNet | 0.27 | 0.70 | 0.110 |
| Decile_Ensemble | 0.19 | 0.70 | 0.075 |
| HRP_Ensemble | 0.10 | 0.70 | 0.045 |
| VolScaled_Huber | 0.03 | 0.70 | 0.030 |

![Overfitting Audit](../results/figures/fig6_overfitting_audit.png)

---

## 7. 中美双市场实证对照：中国 A 股沪深 300 因子异象反转与交易制度摩擦

为检验第 2 节关于卖空约束驱动低波动异象的金融经济学推断，本研究将完全相同的 24 因子构造、行业中性化预处理与 Walk-Forward 流程迁移至中国 A 股市场，选取沪深 300 指数内覆盖 8 大主要行业（每行业 7 只）的 **56 只高流动性代表成分股**（`2016-01-04` 至 `2026-12-17`，共 2659 个交易日），以华泰柏瑞沪深 300 ETF（`510300.SS`）为市场基准。

### 7.1 美股 S&P 500 与中国 A 股沪深 300 因子 ICIR 显著分化（Top 10 差值）

| 因子名称 | 经济维度 | 美股 ICIR (NW-t) | A 股 ICIR (NW-t) | ICIR 差值 (CN - US) |
| --- | --- | ---: | ---: | ---: |
| `corwin_schultz_spread_21d` | Liquidity & Microstructure | 0.164 (3.73) | -0.123 (-2.44) | -0.287 |
| `parkinson_vol_21d` | Range & Higher Moments | -0.129 (-2.84) | 0.096 (1.91) | +0.225 |
| `garman_klass_vol_21d` | Range & Higher Moments | -0.127 (-2.79) | 0.089 (1.78) | +0.216 |
| `high_52w_ratio` | Momentum & Reversal | -0.058 (-1.25) | 0.149 (2.88) | +0.207 |
| `ivol_63d` | Idiosyncratic Risk | -0.098 (-2.15) | 0.098 (1.91) | +0.196 |
| `downside_vol_63d` | Idiosyncratic Risk | -0.127 (-2.79) | 0.066 (1.29) | +0.193 |
| `bab_beta_126d` | Systematic Risk | -0.138 (-3.01) | 0.045 (0.87) | +0.183 |
| `ivol_21d` | Idiosyncratic Risk | -0.095 (-2.15) | 0.088 (1.79) | +0.183 |
| `max_ret_21d` | Range & Higher Moments | -0.086 (-1.95) | 0.081 (1.65) | +0.167 |
| `downside_beta_126d` | Systematic Risk | -0.105 (-2.28) | 0.013 (0.26) | +0.118 |

上述中美双市场对照呈现清晰的对称结构：在机构主导、融券便利的标普 500 大盘蓝筹池中，高波动与高 Beta 体现正向风险补偿；在卖空渠道受限且散户投机偏好显著的中国 A 股市场，`parkinson_vol_21d`、`garman_klass_vol_21d`、`ivol_63d` 与 `max_ret_21d` 全部翻转为正向显著（ICIR 提升 `+0.17` 至 `+0.23`），高 52 周价格比 `high_52w_ratio`（ICIR `+0.149`，NW-t `+2.88`）与 `pv_corr_21d`（ICIR `+0.138`，NW-t `+2.88`）位居全部因子前列，直接呼应了 Stambaugh, Yu & Yuan (2015) 与 Liu, Stambaugh & Yuan (2019) 对中国股票市场异象机制的实证结论。

### 7.2 含 T+1、涨跌停拦截与单边印花税的沪深 300 行业中性增强实证

在样本外 `2021-01-14` 至 `2026-12-17`（1435 个交易日）区间，回测模块按中国 A 股现行制度严格实施：T+1 持有约束、主板 ±10% 与创业板（`300xxx.SZ`）±20% 涨跌停封板不可交易过滤（涨停封板拦截买入、跌停封板拦截卖出），以及买入 5 bps 佣金滑点与卖出 10 bps 综合摩擦（含 5 bps 证券交易印花税）。

| 策略名称 | 净年化 | 基准年化 (`510300.SS`) | 年化超额 | 跟踪误差 | 信息比率 IR | 最大回撤 | 年化换手 | 涨停/跌停拦截次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CSI300_Enhanced_EqualWeight** | 0.10% | -3.69% | 3.43% | 9.43% | 0.36 | -24.58% | 3.50x | 6 / 5 |
| CSI300_Enhanced_Ridge | -0.94% | -3.69% | 2.58% | 8.88% | 0.29 | -23.75% | 3.33x | 11 / 10 |
| CSI300_Enhanced_ElasticNet | -0.94% | -3.69% | 2.57% | 8.89% | 0.29 | -23.77% | 3.30x | 9 / 10 |
| CSI300_Enhanced_Ensemble | -0.95% | -3.69% | 2.56% | 8.90% | 0.29 | -23.76% | 3.42x | 10 / 8 |

![US vs China Comparison](../results/figures/fig7_us_vs_cn_comparison.png)

双市场模型对比揭示了监督学习在结构切换期的适用边界：2016–2020 年中国 A 股初始训练期处于大盘核心资产成长风格主线，而 2021 年之后切换为低波动与高股息风格主导。受风格切换影响，在旧周期拟合参数的线性与非线性监督模型在 2021–2026 样本外出现负向 Rank IC（`-0.015` 至 `-0.021`），而依靠经济学先验构造的零参数 `EqualWeight` 组合保持 `+0.0285` 的样本外 Rank IC（ICIR `0.130`，NW-t `1.89`，胜率 `55.9%`），并在严格执行 A 股涨跌停拦截与卖出单边印花税后实现 `+3.43%/年` 的净超额收益与 `0.36` 的信息比率，印证了 DeMiguel, Garlappi & Uppal (2009) 关于参数估计误差在状态剧烈迁移时可能导致复杂估计器劣于等权先验的经典命题。

---

## 8. 研究局限性与严谨边界声明

1. **幸存者偏差披露**：基于公开 Yahoo Finance 数据选取当前标普 500 指数内 88 只代表股与沪深 300 指数内 56 只代表股，在纯多头视角下存在静态池幸存者偏差；在严格美元中性与 11 行业中性的美股多空横截面组合中，该偏差在多空两端部分抵消，实盘级别研究仍应迁移至 WRDS CRSP/Compustat 或 A 股 Point-in-Time 历史动态成分股数据库并计入退市收益。
2. **盘口流动性与借券成本**：美股摩擦模型涵盖线性佣金滑点与基于成交额的平方根市场冲击成本，尚未接入个股实时融券费率（Hard-to-Borrow Fee）；A 股回测已覆盖 T+1、涨跌停封板拦截与卖出端单边 5 bps 印花税，尚未接入日内限价订单簿（LOB）微观执行切片。
3. **跨市场模型拓展方向**：鉴于 A 股样本在 2021 年前后发生显著风格切换，后续可引入带指数时间衰减权重的滚动回归（Exponentially Weighted Walk-Forward）及估值/盈利基本面因子，提升监督学习模型在非平稳宏观状态转换期的适应能力。
