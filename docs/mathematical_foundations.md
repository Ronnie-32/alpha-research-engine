# Mathematical Foundations of `alpha-research-engine`

本文档系统给出本项目核心模块的完整数学推导，便于复核代码实现的理论一致性，并直接服务于金融工程与金融数学（清北金融硕士/金工、Columbia MSFE/MAFN）技术面试与笔试推导。

**目录**：
1. [市场微观结构与统计套利因子推导](#1-市场微观结构与统计套利因子推导)
2. [截面预处理与 Fama-MacBeth / Newey-West 计量推断](#2-截面预处理与-fama-macbeth--newey-west-计量推断)
3. [泄漏防护交叉验证与多重检验过拟合统计学](#3-泄漏防护交叉验证与多重检验过拟合统计学)
4. [高维协方差收缩与凸组合优化 KKT 条件](#4-高维协方差收缩与凸组合优化-kkt-条件)
5. [多因子绩效归因与非线性市场冲击模型](#5-多因子绩效归因与非线性市场冲击模型)

---

## 1. 市场微观结构与统计套利因子推导

### 1.1 Corwin-Schultz (2012) 日频高低价买卖价差估计

假设资产真实对数价格服从零漂移扩散过程，方差为 $\sigma^2$，真实买卖价差比例为 $S$。在单日交易中，观测到的最高价通常对应买方发起成交（包含半个价差上偏），最低价通常对应卖方发起成交（包含半个价差下偏）：

$$\ln\left(\frac{H_t^O}{L_t^O}\right) = \ln\left(\frac{H_t^A}{L_t^A}\right) + \ln\left(\frac{2 + S}{2 - S}\right)$$

令 $\alpha = \ln\left(\frac{2+S}{2-S}\right)$。Parkinson (1980) 给出连续扩散极差的矩关系：

$$\mathbb{E}\left[\left(\ln\frac{H_t^A}{L_t^A}\right)^2\right] = k_1 \sigma^2, \quad k_1 = 4\ln 2 \approx 2.7726$$

$$\mathbb{E}\left[\ln\frac{H_t^A}{L_t^A}\right] = k_2 \sigma, \quad k_2 = \sqrt{\frac{8}{\pi}} \approx 1.5958$$

定义连续两日极差平方和 $\beta$ 与两日合并窗口极差平方 $\gamma$：

$$\beta_t = \left(\ln\frac{H_t}{L_t}\right)^2 + \left(\ln\frac{H_{t-1}}{L_{t-1}}\right)^2, \qquad \gamma_t = \left(\ln\frac{\max(H_t, H_{t-1})}{\min(L_t, L_{t-1})}\right)^2$$

随着窗口长度由 $1$ 日变为 $2$ 日，扩散方差分量按 $2$ 倍增长，而买卖价差 $\alpha$ 保持常数。联立期望方程消去未知波动率 $\sigma$，求得：

$$\hat{\alpha}_t = \max\left(0,\; \frac{\sqrt{2\beta_t} - \sqrt{\beta_t}}{3 - 2\sqrt{2}} - \sqrt{\frac{\gamma_t}{3 - 2\sqrt{2}}}\right)$$

反解有效买卖价差估计量：

$$\hat{S}_t = \frac{2\left(e^{\hat{\alpha}_t} - 1\right)}{1 + e^{\hat{\alpha}_t}}$$

代码对应位置：`src/alpha_engine/factors/library.py` 中 `_corwin_schultz_spread`。

### 1.2 Avellaneda-Lee (2010) 滚动主成分统计套利与均值回归

设窗口 $[t - W + 1, t]$ 内的标准化收益率矩阵为 $R_t \in \mathbb{R}^{W \times N}$。对其进行截断奇异值分解（Truncated SVD）：

$$R_t = U \Sigma V^\top \approx U_K \Sigma_K V_K^\top, \quad K = 3$$

前 $K$ 个主成分张成市场及隐性行业/风格系统风险因子子空间。投影残差矩阵为：

$$E_t = (R_t - U_K \Sigma_K V_K^\top)\operatorname{diag}(\hat{\sigma}_t)$$

假设残差累积过程 $X_{i,s} = \sum_{u \le s} E_{i,u}$ 服从离散化 Ornstein-Uhlenbeck 均值回归过程：

$$dX_i(s) = \kappa_i (\mu_i - X_i(s))\,ds + \sigma_{\epsilon, i}\,dW_i(s)$$

在滚动窗口末端 $t$，过去 $L$ 日标准化累积残差反向信号定义为：

$$z^{\text{PCA}}_{i,t} = -\frac{\sum_{u=t-L+1}^{t} E_{i,u}}{\hat{\sigma}_{\epsilon, i}\sqrt{L}}$$

由于 SVD 严格在历史子矩阵 $[t-W+1, t]$ 上独立执行，任意时刻的投影基均不包含 $t+1$ 及之后的任何行情信息。代码对应位置：`src/alpha_engine/factors/library.py` 中 `_rolling_pca_residual_reversal`。

---

## 2. 截面预处理与 Fama-MacBeth / Newey-West 计量推断

### 2.1 MAD 缩尾与横截面秩归一化

对任意交易日 $t$ 的截面因子向量 $x_t \in \mathbb{R}^N$，令中位数 $m_t = \operatorname{median}(x_t)$，中位数绝对偏差 $\operatorname{MAD}_t = \operatorname{median}(|x_t - m_t|)$。在正态分布下一致性尺度系数为 $c = 1/\Phi^{-1}(0.75) \approx 1.4826$，将超出 $[m_t - 5 c\,\operatorname{MAD}_t,\; m_t + 5 c\,\operatorname{MAD}_t]$ 的极端观测截断。随后在各 GICS 行业内扣除均值并执行 Gu, Kelly & Xiu (2020) 截面秩映射：

$$\tilde{x}_{i,t} = 2 \cdot \frac{\operatorname{rank}(x_{i,t})}{N_t + 1} - 1 \in [-1, 1]$$

该映射消除横截面分布偏态与厚尾杠杆点，同时保持所有特征处于统一的无量纲区间。

### 2.2 Fama-MacBeth 两步法与 Newey-West HAC 标准误

第一步：在每个交易日 $t = 1, \dots, T$ 独立执行横截面普通最小二乘回归：

$$r_{i, t \to t+h} = \alpha_t + \lambda_t \tilde{x}_{i,t} + u_{i,t}$$

第二步：对时间序列 $\{\hat{\lambda}_t\}_{t=1}^{T}$ 计算均值 $\bar{\lambda} = \frac{1}{T}\sum_{t=1}^T \hat{\lambda}_t$。由于多日远期收益标签存在 $h-1$ 阶移动平均序列自相关，常规独立同分布标准误会严重低估真实方差。采用 Newey & West (1987) Bartlett 核自相关异方差一致（HAC）长程方差估计量：

$$\hat{\Omega}_{\text{HAC}} = \hat{\Gamma}_0 + \sum_{\ell=1}^{L} \left(1 - \frac{\ell}{L + 1}\right)\left(\hat{\Gamma}_\ell + \hat{\Gamma}_\ell^\top\right), \quad \hat{\Gamma}_\ell = \frac{1}{T}\sum_{t=\ell+1}^{T} e_t e_{t-\ell}^\top$$

Bartlett 核权重 $w_\ell = 1 - \frac{\ell}{L+1} > 0$ 保证方差矩阵在有限样本下始终半正定。

---

## 3. 泄漏防护交叉验证与多重检验过拟合统计学

### 3.1 PurgedKFold 与 CPCV 零重叠集合定义

每条面板观测 $j$ 关联时间区间 $[t_{j,0}, t_{j,1}]$，其中 $t_{j,1} = t_{j,0} + h$ 为远期收益标签的完全实现日期。给定测试折时间跨度 $[T_{\text{start}}, T_{\text{end}}]$，记测试集最晚标签结束日为 $T_{\text{end}}^* = \max_{j \in \mathcal{I}_{\text{test}}} t_{j,1}$，禁运期终止日为 $T_{\text{emb}} = T_{\text{end}} + \Delta_{\text{emb}}$。训练集保留索引集合严格满足：

$$\mathcal{I}_{\text{train}} = \left\{ j \notin \mathcal{I}_{\text{test}} \;\middle|\; (t_{j,1} < T_{\text{start}} \;\lor\; t_{j,0} > T_{\text{end}}^*) \;\land\; \neg(T_{\text{end}} < t_{j,0} \le T_{\text{emb}}) \right\}$$

在 Combinatorial Purged CV (CPCV) 中，将时间轴等分为 $N$ 块并每次选取 $k$ 块作为测试集，总共生成 $\binom{N}{k}$ 个划分，从中可无缝拼接出 $\phi(N, k) = \frac{k}{N}\binom{N}{k}$ 条完整覆盖全样本的独立样本外路径。

### 3.2 Probabilistic Sharpe Ratio (PSR) 与 Deflated Sharpe Ratio (DSR)

设日频收益率序列长度为 $T$，非年化样本夏普比率为 $\widehat{\mathrm{SR}} = \hat{\mu}/\hat{\sigma}$，样本偏度为 $\hat{\gamma}_3$，皮尔逊峰度为 $\hat{\gamma}_4$（正态分布下 $\hat{\gamma}_4 = 3$）。Lo (2002) 与 Mertens (2002) 推导出非正态收益下样本夏普比率的渐近标准误：

$$\hat{\sigma}_{\widehat{\mathrm{SR}}} = \sqrt{\frac{1 - \hat{\gamma}_3 \widehat{\mathrm{SR}} + \frac{\hat{\gamma}_4 - 1}{4}\widehat{\mathrm{SR}}^2}{T - 1}}$$

由此定义超越基准夏普比率 $\mathrm{SR}^*$ 的概率夏普比率：

$$\mathrm{PSR}(\mathrm{SR}^*) = \Phi\left(\frac{\widehat{\mathrm{SR}} - \mathrm{SR}^*}{\hat{\sigma}_{\widehat{\mathrm{SR}}}}\right)$$

当研究者经过 $M$ 次独立试验并选取最优策略时，即使全部策略真实夏普均为零，样本最大值的期望仍严格为正。依据极值理论（False Strategy Theorem, Bailey & López de Prado 2014），设试验夏普横截面方差为 $V[\{\widehat{\mathrm{SR}}_m\}]$, 欧拉-马歇罗尼常数 $\gamma_{\text{EM}} \approx 0.57721566$，零假设下期望最大夏普门槛为：

$$\mathrm{SR}_0^* = \sqrt{V[\{\widehat{\mathrm{SR}}_m\}]} \left[(1 - \gamma_{\text{EM}})\,\Phi^{-1}\!\left(1 - \frac{1}{M}\right) + \gamma_{\text{EM}}\,\Phi^{-1}\!\left(1 - \frac{1}{M e}\right)\right]$$

将 $\mathrm{SR}_0^*$ 代入 PSR 即得紧缩夏普比率：

$$\mathrm{DSR} = \mathrm{PSR}(\mathrm{SR}_0^*) = \Phi\left(\frac{\widehat{\mathrm{SR}} - \mathrm{SR}_0^*}{\hat{\sigma}_{\widehat{\mathrm{SR}}}}\right)$$

### 3.3 Combinatorial Symmetric Cross-Validation (CSCV) 与 PBO

将 $M$ 个候选策略的日频净收益矩阵 $R \in \mathbb{R}^{T \times M}$ 按时间切分为偶数 $S$ 个等长子块。遍历全部 $\binom{S}{S/2}$ 种将 $S/2$ 个子块划为样本内（IS）、其余 $S/2$ 个划为样本外（OOS）的对称组合 $c$：

1. 在 IS 中找出夏普比率最高的策略索引 $n^*(c) = \arg\max_m \widehat{\mathrm{SR}}_{\text{IS}, m}(c)$；
2. 计算该策略在 OOS 全部候选策略中的相对分位排名 $\bar{\omega}_c \in (0, 1)$；
3. 计算对数几率 $\lambda_c = \ln\left(\frac{\bar{\omega}_c}{1 - \bar{\omega}_c}\right)$。

回测过拟合概率定义为 IS 冠军在 OOS 表现低于中位数的比例：

$$\mathrm{PBO} = \mathbb{P}(\lambda_c < 0) = \frac{1}{\binom{S}{S/2}} \sum_{c} \mathbb{I}(\lambda_c < 0)$$

---

## 4. 高维协方差收缩与凸组合优化 KKT 条件

### 4.1 Ledoit-Wolf 最优解析收缩估计

当截面维数 $N$ 与时间样本 $T$ 的比值 $q = N/T$ 不可忽略时，Marchenko-Pastur 定律指出独立同分布白噪声样本协方差矩阵的特征值散布在 $[\sigma^2(1 - \sqrt{q})^2, \sigma^2(1 + \sqrt{q})^2]$，导致最小特征值向零塌缩、条件数 $\kappa(S) = \lambda_{\max}/\lambda_{\min}$ 剧烈膨胀。Ledoit & Wolf (2004) 求解 Frobenius 范数二次损失最小化的线性收缩组合：

$$\min_{\delta \in [0, 1]} \;\mathbb{E}\left[\,\left\|(1 - \delta)S + \delta F - \Sigma\right\|_F^2\,\right]$$

其中 $F = \frac{\operatorname{tr}(S)}{N} I_N$。对该凸二次目标求导并置零，闭式最优收缩强度为：

$$\delta^* = \frac{\mathbb{E}\left[\|S - \Sigma\|_F^2\right]}{\mathbb{E}\left[\|S - F\|_F^2\right]}$$

最优收缩矩阵 $\hat{\Sigma}_{\text{LW}} = (1 - \hat{\delta}^*)S + \hat{\delta}^* F$ 保持严格对称正定，并大幅压低条件数。

### 4.2 交易成本感知凸二次规划与不交易区间（No-Trade Zone）证明

本项目的核心组合优化器求解以下严格凸问题：

$$\begin{aligned}
\max_{w \in \mathbb{R}^N} \quad & \alpha^\top w - \frac{\gamma}{2} w^\top \Sigma_{\text{LW}} w - c_{\text{tc}}\|w - w_{\text{prev}}\|_1 - \sum_{i=1}^{N} \lambda_i (w_i - w_{\text{prev}, i})^2 \\
\text{s.t.} \quad & \mathbf{1}^\top w = 0, \qquad \|w\|_1 \le L, \qquad |w_i| \le w_{\max}, \\
& |\beta^\top w| \le \tau_\beta, \qquad \left|\sum_{i \in \mathcal{S}_k} w_i\right| \le \tau_{\text{sec}} \quad (\forall k = 1, \dots, 11)
\end{aligned}$$

其中年化预期超额收益依据 Grinold & Kahn (1999) 主动管理基本定律构造：$\alpha_i = \mathrm{IC} \cdot \sqrt{B_{\text{eff}}} \cdot \sigma_{\text{ann}, i} \cdot z_i$。

考虑内点可行域内第 $i$ 只股票关于权重变动 $\Delta w_i = w_i - w_{\text{prev}, i}$ 的一阶次梯度 KKT 最优性条件。令 $g_i(w) = \alpha_i - \gamma (\Sigma_{\text{LW}} w)_i - \nu_{\text{net}} - \mu_\beta \beta_i - \mu_{\text{sec}(i)}$ 为扣除全部约束拉格朗日乘子后的边际风险调整后预期收益。由于 L1 范数在 $\Delta w_i = 0$ 处的次微分集合为 $[-1, 1]$，KKT 条件给出：

$$0 \in -g_i(w^*) + 2\lambda_i \Delta w_i^* + c_{\text{tc}} \cdot \partial |\Delta w_i^*|$$

因此，当且仅当该股票在旧持仓 $w_{\text{prev}}$ 处的边际风险调整 Alpha 满足：

$$\left|g_i(w_{\text{prev}})\right| \le c_{\text{tc}}$$

最优解精确满足 $\Delta w_i^* = 0$，即该股票落入宽度为 $[-c_{\text{tc}}, +c_{\text{tc}}]$ 的**不交易区间（No-Trade Zone）**，仓位完全保持不变。只有当新信号的边际风险调整增量超过单边交易成本门槛 $c_{\text{tc}}$ 时，优化器才触发调仓，且二次冲击项 $2\lambda_i \Delta w_i$ 进一步对低流动性股票执行平滑分批调仓。

### 4.3 层次风险平价（Hierarchical Risk Parity, HRP）度规与递归二分

相关系数 $\rho_{i,j} \in [-1, 1]$ 自身不满足三角不等式，因此不能直接作为欧氏聚类距离。López de Prado (2016) 构造满足非负性、对称性、同一性与三角不等式的严格距离度量：

$$d_{i,j} = \sqrt{\frac{1}{2}\left(1 - \rho_{i,j}\right)} \in [0, 1]$$

在距离矩阵 $D = (d_{i,j})$ 上执行层次聚合聚类并提取叶节点顺序 $\pi$ 对协方差矩阵执行准对角化重排，使高相关性资产沿对角块聚集。随后对排序后的资产集合递归二分 $\mathcal{C} = \mathcal{C}_L \cup \mathcal{C}_R$，对左右子簇各自采用逆方差组合（IVP）估计簇方差 $V_L = w_{\text{IVP}, L}^\top \Sigma_L w_{\text{IVP}, L}$ 与 $V_R = w_{\text{IVP}, R}^\top \Sigma_R w_{\text{IVP}, R}$，按下列分配系数更新子簇权重：

$$\alpha_L = 1 - \frac{V_L}{V_L + V_R}, \qquad \alpha_R = 1 - \alpha_L$$

整个过程完全避免对高维协方差矩阵求逆，将其分别应用于多头候选池与空头候选池后按等杠杆合并，即可构造稳健的美元中性多空 HRP 基准组合。

---

## 5. 多因子绩效归因与非线性市场冲击模型

### 5.1 零成本自融资组合的 Fama-French 六因子回归

设多空组合权重满足 $\sum_{i=1}^N w_{i,t} = 0$，记多头腿权重 $w^+_{i,t} = \max(w_{i,t}, 0)$ 与空头腿权重 $w^-_{i,t} = \max(-w_{i,t}, 0)$，则 $\sum_i w^+_{i,t} = \sum_i w^-_{i,t} = \frac{L}{2}$。在无摩擦基准下，多头超额收益与空头超额收益之差为：

$$R_{p,t+1} = \sum_{i} w^+_{i,t}(r_{i,t+1} - r_{f,t+1}) - \sum_{i} w^-_{i,t}(r_{i,t+1} - r_{f,t+1}) = \sum_{i} w_{i,t} r_{i,t+1}$$

无风险利率项 $r_{f,t+1}$ 在多空两端精确抵消。因此对美元中性组合执行 Fama-French 五因子叠加 Carhart 动量因子归因时，左侧直接采用组合净收益率 $R^{\text{net}}_{p,t}$：

$$R^{\text{net}}_{p,t} = \alpha + \beta_{\text{Mkt}}\mathrm{MktRF}_t + \beta_{\text{SMB}}\mathrm{SMB}_t + \beta_{\text{HML}}\mathrm{HML}_t + \beta_{\text{RMW}}\mathrm{RMW}_t + \beta_{\text{CMA}}\mathrm{CMA}_t + \beta_{\text{UMD}}\mathrm{UMD}_t + \varepsilon_t$$

年化信息比率（Information Ratio）定义为 $\mathrm{IR} = \frac{252\hat{\alpha}}{\sqrt{252}\,\hat{\sigma}_\varepsilon}$。

### 5.2 线性滑点与平方根市场冲击成本

依据市场微观结构实证规律（Almgren et al., 2005; Barra Market Impact Model），单笔大额订单引起的平均执行价格冲击与日波动率及订单占日均成交额比例的平方根成正比：

$$\frac{\Delta P_i}{P_i} \approx \eta \cdot \sigma_i \sqrt{\frac{|Q_i|}{\mathrm{ADV}_i}}$$

将价格冲击乘以调仓权重绝对值 $|\Delta w_i|$ 并叠加固定线性双边费率 $c_{\text{bps}}$（佣金、交易所费用与半买卖价差），单次调仓总交易成本为：

$$\mathrm{TC}_t = c_{\text{bps}} \sum_{i=1}^N |\Delta w_{i,t}| + \eta_{\text{imp}} \sum_{i=1}^N \sigma_{i,t} \sqrt{\frac{\mathrm{median}(\mathrm{ADV}_t)}{\mathrm{ADV}_{i,t}}} \, |\Delta w_{i,t}|^{3/2}$$


