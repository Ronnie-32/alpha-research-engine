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


def build_readme(root_dir: Path, repo_slug: str = "Ronnie-32/alpha-research-engine") -> Path:
    tables_dir = root_dir / "results" / "tables"
    with (tables_dir / "experiment_summary.json").open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    strat_df = pd.read_csv(tables_dir / "strategy_performance.csv")
    model_df = pd.read_csv(tables_dir / "model_comparison.csv")
    ff6_df = pd.read_csv(tables_dir / "ff6_attribution.csv")
    exp_df = pd.read_csv(tables_dir / "exposure_audit.csv")
    dsr_df = pd.read_csv(tables_dir / "overfitting_dsr_audit.csv")

    ds = summary["dataset"]
    cov = summary["covariance_summary"]
    ovf = summary["overfitting_audit"]

    qp_row = strat_df[strat_df["strategy"] == "Convex_QP_Ensemble"].iloc[0]
    dec_row = strat_df[strat_df["strategy"] == "Decile_Ensemble"].iloc[0]
    qp_ff6 = ff6_df[ff6_df["strategy"] == "Convex_QP_Ensemble"].iloc[0]
    qp_exp = exp_df[exp_df["strategy"] == "Convex_QP_Ensemble"].iloc[0]
    qp_dsr = dsr_df[dsr_df["trial_name"] == "Convex_QP_Ensemble"].iloc[0]

    strat_lines = [
        "| Strategy | Gross CAGR | Net CAGR | Net Vol | Net Sharpe | Sortino | Max DD | 1W Turnover | PSR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in strat_df.iterrows():
        name = f"**{r['strategy']}**" if r["strategy"] == "Convex_QP_Ensemble" else str(r["strategy"])
        strat_lines.append(
            f"| {name} | {_fmt_pct(r['gross_cagr'])} | {_fmt_pct(r['net_cagr'])} | "
            f"{_fmt_pct(r['net_vol'])} | {_fmt_num(r['net_sharpe'])} | {_fmt_num(r['net_sortino'])} | "
            f"{_fmt_pct(r['max_drawdown'])} | {_fmt_num(r['ann_turnover_one_way'])}x | {_fmt_num(r['psr_vs_zero'], 3)} |"
        )

    model_lines = [
        "| Model | Mean OOS Rank IC | ICIR | IC NW t-stat | IC Hit Rate | OOS R² (%) | DM vs EQ t-stat |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in model_df.iterrows():
        name = f"**{r['model']}**" if r["model"] == "Ensemble" else str(r["model"])
        model_lines.append(
            f"| {name} | {_fmt_num(r['mean_oos_rank_ic'], 4)} | {_fmt_num(r['icir'], 3)} | "
            f"{_fmt_num(r['ic_nw_tstat'], 2)} | {_fmt_pct(r['ic_hit_rate'], 1)} | "
            f"{_fmt_num(r['r2_oos_pct'], 3)} | {_fmt_num(r['dm_vs_eq_rank_t'], 2)} |"
        )

    content = f"""# alpha-research-engine

[![Quant Engine CI](https://github.com/{repo_slug}/actions/workflows/ci.yml/badge.svg)](https://github.com/{repo_slug}/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

**End-to-End Cross-Sectional Equity Alpha Discovery, Leakage-Free Walk-Forward Validation, and Transaction-Cost-Aware Convex Portfolio Optimization**

面向顶级金融工程/金融数学研究生项目申请（清华大学五道口/经管、北京大学光华/数院、Columbia MSFE/MAFN）及量化研究岗位的机构级开源实证研究引擎。全流程严格基于真实美国股市行情与 Kenneth French 官方风险因子数据运行，杜绝任何模拟数据与前视偏差。

---

## Core Empirical Highlights ({ds['oos_start_date']} to {ds['oos_end_date']} OOS)

- **Real Market Universe**: **{ds['n_tickers']}** liquid S&P 500 equities balanced across all **11 GICS sectors** ({ds['start_date']} to {ds['end_date']}, **{ds['n_trading_days']}** trading days), paired with SPY/VIX/Treasury macro states and official **Kenneth French FF5 + Momentum** daily factors.
- **Zero Look-Ahead Verification**: 24 academically grounded cross-sectional factors (including Corwin-Schultz effective bid-ask spreads and Avellaneda-Lee rolling SVD statistical-arbitrage residuals) verified by an automated future-tampering unit test (`tests/test_no_lookahead.py`).
- **Leakage-Free Walk-Forward ML**: 7 linear, robust, tree, and bagged neural models trained on sector-neutralized {ds['forward_horizon_days']}-day forward returns across **{ds['n_retrains']}** quarterly expanding-window retrains with non-overlapping labels, strict `label_end_date <= retrain_date` isolation, and **PurgedKFold + Embargo** hyperparameter selection.
- **Well-Conditioned Risk & Convex Optimization**: Ledoit-Wolf analytical shrinkage reduces median sample covariance condition number from **{cov['median_cond_sample']:.1f}** to **{cov['median_cond_lw']:.1f}**. CVXPY (`CLARABEL`) solves a Grinold-Kahn signal-scaled convex QP with dollar, beta, and 11-sector neutrality plus an L1 turnover no-trade zone and liquidity-weighted quadratic market impact.
- **Post-Cost Performance (5 bps linear + sqrt market impact)**: `Convex_QP_Ensemble` delivers **{_fmt_pct(qp_row['net_cagr'])}** net CAGR, **{_fmt_pct(qp_row['net_vol'])}** annualized volatility, **{_fmt_num(qp_row['net_sharpe'])}** net Sharpe ratio, and **{_fmt_pct(qp_row['max_drawdown'])}** maximum drawdown, cutting annualized one-way turnover from **{_fmt_num(dec_row['ann_turnover_one_way'])}x** (Decile L/S) to **{_fmt_num(qp_row['ann_turnover_one_way'])}x**.
- **Factor Attribution & Overfitting Audit**: Fama-French 6-factor regression yields **{_fmt_pct(qp_ff6['alpha_ann'])}** annualized net alpha (Newey-West HAC $t = {_fmt_num(qp_ff6['alpha_nw_tstat'])}$, $p = {qp_ff6['alpha_nw_pval']:.4f}$) with realized SPY beta **{_fmt_num(qp_exp['realized_spy_beta'], 3)}**. Across **{ovf['n_trials']}** candidate trials and **{ovf['cscv_n_combinations']}** CSCV splits, Probability of Backtest Overfitting **PBO = {_fmt_pct(ovf['cscv_pbo'], 1)}** and Deflated Sharpe Ratio **DSR = {_fmt_num(qp_dsr['dsr'], 3)}**.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Data["1. Market & Factor Data Layer"]
        YF["Yahoo Finance OHLCV + SPY / VIX / TNX / IRX"]
        KF["Kenneth French Daily FF5 + UMD"]
    end

    subgraph Alpha["2. Alpha Engineering & Diagnostics"]
        F24["24 Factors across 6 Economic Pillars"]
        PREP["MAD Winsorization + 11-Sector Neutralize + Rank [-1, 1]"]
        DIAG["Vectorized Rank IC / Fama-MacBeth / Newey-West HAC"]
    end

    subgraph ML["3. Leakage-Free Walk-Forward ML"]
        PKF["PurgedKFold + Embargo + label_end_date Isolation"]
        MODELS["EqualWeight / Ridge / ElasticNet / Huber / LightGBM / 3-Seed MLP / Ensemble"]
    end

    subgraph Port["4. Risk Model & Convex Portfolio Engine"]
        COV["Ledoit-Wolf Shrinkage Covariance + Vasicek Beta"]
        OPT["CVXPY Convex QP (Dollar/Beta/Sector Neutral + L1 No-Trade Zone + Quadratic Impact)"]
        BT["T->T+1 Drift Backtester + Linear & Sqrt Impact TC"]
    end

    subgraph Audit["5. Institutional Attribution & Overfitting Audit"]
        FF6["FF5+UMD Newey-West Regression & VIX Regimes"]
        OVF["CSCV-PBO (924 Splits) & Deflated Sharpe Ratio (DSR)"]
        FIG["Publication Figures (PDF + 300 DPI PNG) & Academic Reports"]
    end

    YF --> F24
    F24 --> PREP --> DIAG
    PREP --> PKF --> MODELS
    MODELS --> OPT
    YF --> COV --> OPT
    OPT --> BT
    BT --> FF6
    KF --> FF6
    BT --> OVF
    FF6 --> FIG
    OVF --> FIG
```

---

## Out-of-Sample Empirical Results

### Walk-Forward ML Prediction Horse Race

{chr(10).join(model_lines)}

### Portfolio Construction & Net Performance Comparison (Post 5 bps + Sqrt Impact)

{chr(10).join(strat_lines)}

---

## Publication-Quality Visual Evidence

| Factor Diagnostics & Correlation | ML Walk-Forward Horse Race |
| :---: | :---: |
| ![Factor Diagnostics](results/figures/fig1_factor_diagnostics.png) | ![ML Horse Race](results/figures/fig2_ml_horse_race.png) |

| Net Wealth & Underwater Drawdown | Transaction Cost Sensitivity & Covariance Conditioning |
| :---: | :---: |
| ![Portfolio Performance](results/figures/fig3_portfolio_performance.png) | ![Cost and Covariance](results/figures/fig4_cost_and_covariance.png) |

| Fama-French 6-Factor Attribution & VIX Regimes | CSCV-PBO & Deflated Sharpe Ratio Audit |
| :---: | :---: |
| ![FF6 Attribution](results/figures/fig5_ff6_attribution_and_regimes.png) | ![Overfitting Audit](results/figures/fig6_overfitting_audit.png) |

---

## Repository Structure

```text
alpha-research-engine/
├── .github/workflows/ci.yml              # GitHub Actions CI (ruff lint + 13 pytest tests)
├── configs/experiment_config.yaml        # Reproducible experiment hyperparameters & constraints
├── src/alpha_engine/
│   ├── data/                             # S&P 500 11-sector universe, Yahoo Finance & Ken French loaders
│   ├── factors/                          # 24 alpha factors, matrix-vectorized preprocessing & Fama-MacBeth
│   ├── validation/                       # PurgedKFold, CPCV, PSR, DSR, CSCV-PBO, Diebold-Mariano
│   ├── models/                           # Zero-leakage walk-forward training & OOS evaluation
│   ├── portfolio/                        # Ledoit-Wolf shrinkage, HRP, CVXPY convex QP & drift backtester
│   ├── analytics/                        # Performance metrics, FF6 HAC attribution & VIX/calendar regimes
│   ├── visualization/                    # Publication-grade PDF/PNG multi-panel plotting engine
│   └── pipeline.py                       # End-to-end research orchestrator
├── scripts/
│   ├── run_full_research.py              # One-command empirical reproduction
│   ├── audit_deliverables.py             # Vector PDF, Word typography & data integrity auditor
│   ├── build_markdown_report.py          # Single-source-of-truth Markdown paper builder
│   ├── build_word_report.py              # Formatted Chinese academic Word report builder (.docx)
│   ├── build_readme.py                   # Automated README synchronization from experiment JSON
│   └── build_resume_templates.py         # Synced CN & EN one-page quant resume builder
├── tests/                                # 13 unit & integration tests (incl. zero look-ahead tampering test)
├── docs/
│   ├── research_report.md                # Full empirical research paper (Markdown)
│   ├── quant_research_report.docx        # Academic writing sample (formatted Word report)
│   ├── mathematical_foundations.md       # Complete derivations (Corwin-Schultz, LW, KKT No-Trade Zone, DSR)
│   └── application_and_interview_guide.md# Tsinghua/PKU/Columbia application, 27 technical Q&As & 4-week plan
│   └── resume_templates.md               # Auto-synced Chinese & English one-page quant resume templates
└── results/
    ├── tables/                           # All empirical CSV/JSON tables
    └── figures/                          # Editable vector PDF + 300 DPI PNG figures
```

---

## Quick Start & Full Reproduction

```bash
# 1. Create and activate an isolated virtual environment
python -m venv .venv
# Windows PowerShell:
.\\.venv\\Scripts\\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install editable package with dev tools
pip install -e ".[dev]"

# 3. Run code lint and all 13 verification tests (including zero look-ahead tampering audit)
ruff check src tests scripts
pytest

# 4. Reproduce the complete 12-year empirical pipeline (downloads real market & Ken French data)
python -u scripts/run_full_research.py

# 5. Rebuild synchronized reports and run full deliverable compliance audit
python -u scripts/build_markdown_report.py
python -u scripts/build_word_report.py
python -u scripts/build_resume_templates.py
python -u scripts/audit_deliverables.py
```

---

## Research Documentation & Application Materials

- **Full Empirical Paper (Markdown)**: [`docs/research_report.md`](docs/research_report.md)
- **Formatted Academic Report (Word Writing Sample)**: [`docs/quant_research_report.docx`](docs/quant_research_report.docx)
- **Mathematical Derivations**: [`docs/mathematical_foundations.md`](docs/mathematical_foundations.md)
- **Tsinghua / PKU / Columbia Application & 27 Technical Interview Q&As**: [`docs/application_and_interview_guide.md`](docs/application_and_interview_guide.md)
- **Synced One-Page Quant Resume Templates (CN & EN)**: [`docs/resume_templates.md`](docs/resume_templates.md)

## Key Academic References

- Avellaneda, M., & Lee, J. H. (2010). Statistical arbitrage in the US equities market. *Quantitative Finance*, 10(7), 761–782.
- Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting, and non-normality. *Journal of Portfolio Management*, 40(5), 94–107.
- Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2017). The probability of backtest overfitting. *Journal of Computational Finance*, 20(4), 39–69.
- Boyd, S., Busseti, E., Diamond, S., Kahn, R. N., Koh, K., Nystrup, P., & Speth, J. (2017). Multi-period trading via convex optimization. *Foundations and Trends in Optimization*, 3(1), 1–76.
- Corwin, S. A., & Schultz, P. (2012). A simple way to estimate bid-ask spreads from daily high and low prices. *Journal of Finance*, 67(2), 719–760.
- Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics*, 116(1), 1–22.
- Gârleanu, N., & Pedersen, L. H. (2013). Dynamic trading with predictable returns and transaction costs. *Journal of Finance*, 68(6), 2309–2340.
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.
- Kozak, S., Nagel, S., & Santosh, S. (2020). Shrinking the cross-section. *Journal of Financial Economics*, 135(2), 271–292.
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. John Wiley & Sons.
- Stambaugh, R. F., Yu, J., & Yuan, Y. (2015). Arbitrage asymmetry and the idiosyncratic volatility puzzle. *Journal of Finance*, 70(5), 1903–1948.
"""
    readme_path = root_dir / "README.md"
    readme_path.write_text(content, encoding="utf-8")
    print(f"README.md 已生成: {readme_path}")
    return readme_path


if __name__ == "__main__":
    build_readme(Path.cwd())
