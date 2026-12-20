from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from alpha_engine.portfolio.backtester import BacktestResult

MM_TO_INCH = 1.0 / 25.4

# 遵循顶刊语义色板规范：同一实体全报告保持固定颜色与线型
CATEGORY_COLORS: dict[str, str] = {
    "Momentum & Reversal": "#3B6FB6",
    "Idiosyncratic Risk": "#C8524C",
    "Range & Higher Moments": "#D98A2B",
    "Liquidity & Microstructure": "#2E8B7A",
    "Systematic Risk": "#7B5EA7",
    "Statistical Arbitrage": "#4D4D4D",
}

MODEL_COLORS: dict[str, str] = {
    "Ensemble": "#1B4F72",
    "LightGBM": "#2E8B7A",
    "MLP_NN": "#7B5EA7",
    "Huber": "#D98A2B",
    "Ridge": "#3B6FB6",
    "ElasticNet": "#C8524C",
    "EqualWeight": "#7F8C8D",
}

STRATEGY_STYLE: dict[str, dict[str, object]] = {
    "Convex_QP_Ensemble": {"color": "#1B4F72", "ls": "-", "lw": 1.6, "label": "Convex QP (LW + TC)"},
    "HRP_Ensemble": {"color": "#2E8B7A", "ls": "-", "lw": 1.3, "label": "HRP Long-Short"},
    "VolScaled_Ensemble": {"color": "#D98A2B", "ls": "--", "lw": 1.2, "label": "Vol-Scaled L/S"},
    "Decile_Ensemble": {"color": "#C8524C", "ls": ":", "lw": 1.2, "label": "Decile L/S (Ensemble)"},
    "Decile_EqualWeight": {"color": "#7F8C8D", "ls": "-.", "lw": 1.0, "label": "Decile L/S (EqualWt)"},
    "SPY_Benchmark": {"color": "#A6ACAF", "ls": "--", "lw": 0.9, "label": "SPY Benchmark"},
}


def _apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "lines.linewidth": 1.1,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )


def _style_axis(ax: plt.Axes, y_grid: bool = True, x_grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    if y_grid:
        ax.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.35, color="#999999")
    if x_grid:
        ax.grid(axis="x", linestyle="--", linewidth=0.45, alpha=0.35, color="#999999")


def _add_panel_letter(ax: plt.Axes, letter: str, x: float = -0.11, y: float = 1.06) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        va="top",
        ha="left",
    )


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [pdf_path, png_path]


def plot_factor_diagnostics(
    factor_summary: pd.DataFrame,
    factor_corr: pd.DataFrame,
    out_dir: Path,
    forward_horizon: int = 21,
) -> list[Path]:
    _apply_publication_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(180.0 * MM_TO_INCH, 92.0 * MM_TO_INCH),
        gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.42},
    )

    # Panel a: 24 因子 ICIR 排序条形图
    df_sorted = factor_summary.sort_values("icir", ascending=True).reset_index(drop=True)
    colors = [CATEGORY_COLORS.get(cat, "#555555") for cat in df_sorted["category"]]
    y_pos = np.arange(len(df_sorted))
    ax_a.barh(y_pos, df_sorted["icir"], color=colors, height=0.72, edgecolor="white", linewidth=0.25)
    ax_a.axvline(0.0, color="#222222", linewidth=0.7, linestyle="-")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(df_sorted["factor"], fontsize=6.2)
    ax_a.set_xlabel(f"Cross-sectional rank ICIR ({forward_horizon}-day forward horizon)")
    _style_axis(ax_a, y_grid=False, x_grid=True)
    _add_panel_letter(ax_a, "a", x=-0.38, y=1.04)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=col, edgecolor="none", label=cat)
        for cat, col in CATEGORY_COLORS.items()
    ]
    ax_a.legend(handles=handles, frameon=False, loc="lower right", fontsize=5.8, handlelength=0.9)

    # Panel b: 因子相关性矩阵热力图（按经济维度排序）
    ordered_factors = (
        factor_summary.sort_values(["category", "icir"], ascending=[True, False])["factor"].tolist()
    )
    corr_ord = factor_corr.loc[ordered_factors, ordered_factors].to_numpy(dtype=float)
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    im = ax_b.imshow(corr_ord, cmap="RdBu_r", norm=norm, aspect="equal", interpolation="nearest")
    ticks = np.arange(len(ordered_factors))
    ax_b.set_xticks(ticks)
    ax_b.set_yticks(ticks)
    ax_b.set_xticklabels(ordered_factors, rotation=90, fontsize=5.4)
    ax_b.set_yticklabels(ordered_factors, fontsize=5.4)
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.044, pad=0.03)
    cbar.set_label("Spearman rank correlation", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.8)
    _add_panel_letter(ax_b, "b", x=-0.28, y=1.04)

    return _save_figure(fig, out_dir, "fig1_factor_diagnostics")


def plot_ml_horse_race(
    ic_series_map: dict[str, pd.Series],
    feature_importance: pd.DataFrame,
    out_dir: Path,
) -> list[Path]:
    _apply_publication_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(180.0 * MM_TO_INCH, 78.0 * MM_TO_INCH),
        gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.36},
    )

    # Panel a: 样本外累计 Rank IC 演化
    order = ["Ensemble", "LightGBM", "MLP_NN", "Huber", "Ridge", "ElasticNet", "EqualWeight"]
    for name in order:
        if name not in ic_series_map:
            continue
        series = ic_series_map[name].dropna()
        cum_ic = series.cumsum()
        lw = 1.6 if name == "Ensemble" else (1.2 if name in ("LightGBM", "Ridge") else 0.95)
        ls = "-" if name in ("Ensemble", "LightGBM", "Ridge", "MLP_NN") else "--"
        ax_a.plot(
            cum_ic.index,
            cum_ic.values,
            label=f"{name} ({series.mean():.4f})",
            color=MODEL_COLORS.get(name, "#444444"),
            linewidth=lw,
            linestyle=ls,
        )
    ax_a.axhline(0.0, color="#333333", linewidth=0.6, linestyle=":")
    ax_a.set_ylabel("Cumulative OOS daily rank IC")
    ax_a.set_xlabel("Out-of-sample trading date")
    ax_a.legend(frameon=False, loc="upper left", fontsize=6.8, ncol=1)
    _style_axis(ax_a, y_grid=True)
    _add_panel_letter(ax_a, "a", x=-0.12, y=1.05)

    # Panel b: Top 15 特征重要性对比 (LightGBM Gain vs Ridge Weight)
    top_imp = feature_importance.head(15).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(top_imp))
    h = 0.36
    ax_b.barh(
        y + h / 2,
        top_imp["lgbm_gain_share"] * 100.0,
        height=h,
        color="#2E8B7A",
        label="LightGBM gain share (%)",
    )
    ax_b.barh(
        y - h / 2,
        top_imp["ridge_abs_share"] * 100.0,
        height=h,
        color="#3B6FB6",
        alpha=0.85,
        label="Ridge |coef| share (%)",
    )
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(top_imp["feature"], fontsize=6.5)
    ax_b.set_xlabel("Normalized feature importance (%)")
    ax_b.legend(frameon=False, loc="lower right", fontsize=6.8)
    _style_axis(ax_b, y_grid=False, x_grid=True)
    _add_panel_letter(ax_b, "b", x=-0.36, y=1.05)

    return _save_figure(fig, out_dir, "fig2_ml_horse_race")


def plot_portfolio_performance(
    backtest_results: dict[str, BacktestResult],
    spy_returns: pd.Series,
    out_dir: Path,
) -> list[Path]:
    _apply_publication_style()
    fig, (ax_a, ax_b) = plt.subplots(
        2,
        1,
        figsize=(180.0 * MM_TO_INCH, 118.0 * MM_TO_INCH),
        sharex=True,
        gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.14},
    )

    # 统一匹配时间轴
    ref_index = next(iter(backtest_results.values())).net_returns.index
    spy_aligned = spy_returns.reindex(ref_index).fillna(0.0)

    # 标注重大宏观压力事件区间
    stress_windows = [
        (pd.Timestamp("2020-02-19"), pd.Timestamp("2020-04-30"), "COVID-19"),
        (pd.Timestamp("2022-01-03"), pd.Timestamp("2022-10-14"), "2022 Rate Hike"),
    ]
    for ax in (ax_a, ax_b):
        for s_dt, e_dt, _ in stress_windows:
            if e_dt >= ref_index.min() and s_dt <= ref_index.max():
                ax.axvspan(s_dt, e_dt, color="#D5D8DC", alpha=0.35, zorder=0)

    plot_order = [
        "Convex_QP_Ensemble",
        "HRP_Ensemble",
        "VolScaled_Ensemble",
        "Decile_Ensemble",
        "Decile_EqualWeight",
    ]
    for name in plot_order:
        if name not in backtest_results:
            continue
        res = backtest_results[name]
        st = STRATEGY_STYLE[name]
        cum = (1.0 + res.net_returns).cumprod()
        dd = (cum / cum.cummax() - 1.0) * 100.0
        sharpe = float((res.net_returns.mean() / res.net_returns.std(ddof=1)) * np.sqrt(252.0))
        ax_a.plot(
            cum.index,
            cum.values,
            color=str(st["color"]),
            linestyle=str(st["ls"]),
            linewidth=float(st["lw"]),
            label=f"{st['label']} (Net SR={sharpe:.2f})",
        )
        ax_b.plot(
            dd.index,
            dd.values,
            color=str(st["color"]),
            linestyle=str(st["ls"]),
            linewidth=float(st["lw"]) * 0.9,
        )

    # 叠加 SPY 基准回撤作为宏观对照（仅在下方面板或弱化显示，避免净值量纲差异压扁市场中性曲线）
    spy_cum = (1.0 + spy_aligned).cumprod()
    spy_dd = (spy_cum / spy_cum.cummax() - 1.0) * 100.0
    ax_b.plot(
        spy_dd.index,
        spy_dd.values,
        color="#99A3A4",
        linestyle="--",
        linewidth=0.9,
        alpha=0.8,
        label="SPY drawdown (reference)",
    )

    ax_a.axhline(1.0, color="#222222", linewidth=0.6, linestyle=":")
    ax_a.set_ylabel("Net cumulative wealth (USD 1 initial)")
    ax_a.legend(frameon=False, loc="upper left", fontsize=7.3, ncol=2)
    _style_axis(ax_a, y_grid=True)
    _add_panel_letter(ax_a, "a", x=-0.08, y=1.04)

    y_top = ax_a.get_ylim()[1]
    for s_dt, e_dt, label in stress_windows:
        if e_dt >= ref_index.min() and s_dt <= ref_index.max():
            mid = s_dt + (e_dt - s_dt) / 2
            ax_a.text(mid, y_top * 0.97, label, ha="center", va="top", fontsize=6.6, color="#566573")

    ax_b.axhline(0.0, color="#222222", linewidth=0.6)
    ax_b.set_ylabel("Drawdown (%)")
    ax_b.set_xlabel("Out-of-sample trading date")
    ax_b.legend(frameon=False, loc="lower left", fontsize=7.0)
    _style_axis(ax_b, y_grid=True)
    _add_panel_letter(ax_b, "b", x=-0.08, y=1.06)

    return _save_figure(fig, out_dir, "fig3_portfolio_performance")


def plot_cost_and_covariance(
    tc_sensitivity: pd.DataFrame,
    cov_diagnostics: pd.DataFrame,
    out_dir: Path,
) -> list[Path]:
    _apply_publication_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(180.0 * MM_TO_INCH, 74.0 * MM_TO_INCH),
        gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.30},
    )

    # Panel a: 交易成本敏感性曲线
    for name in ["Convex_QP_Ensemble", "HRP_Ensemble", "VolScaled_Ensemble", "Decile_Ensemble", "Decile_EqualWeight"]:
        sub = tc_sensitivity[tc_sensitivity["strategy"] == name].sort_values("tc_bps")
        if sub.empty:
            continue
        st = STRATEGY_STYLE[name]
        ax_a.plot(
            sub["tc_bps"],
            sub["net_sharpe"],
            marker="o",
            markersize=3.8,
            color=str(st["color"]),
            linestyle=str(st["ls"]),
            linewidth=float(st["lw"]),
            label=str(st["label"]),
        )
    ax_a.axhline(0.0, color="#222222", linewidth=0.6, linestyle=":")
    ax_a.set_xlabel("One-way linear transaction cost (bps)")
    ax_a.set_ylabel("Annualized net Sharpe ratio")
    ax_a.set_xticks(sorted(tc_sensitivity["tc_bps"].unique()))
    ax_a.legend(frameon=False, loc="upper right", fontsize=6.6)
    _style_axis(ax_a, y_grid=True)
    _add_panel_letter(ax_a, "a", x=-0.14, y=1.05)

    # Panel b: 协方差矩阵条件数 (Sample vs Ledoit-Wolf) 及最优收缩强度
    diag = cov_diagnostics.copy()
    diag["date"] = pd.to_datetime(diag["date"])
    ax_b.semilogy(
        diag["date"],
        diag["cond_sample"],
        color="#C8524C",
        linewidth=1.0,
        alpha=0.85,
        label="Sample covariance cond. number",
    )
    ax_b.semilogy(
        diag["date"],
        diag["cond_lw"],
        color="#1B4F72",
        linewidth=1.35,
        label="Ledoit-Wolf shrinkage cond. number",
    )
    ax_b.set_ylabel("Matrix condition number (log scale)")
    ax_b.set_xlabel("Rebalance date")
    _style_axis(ax_b, y_grid=True)

    ax_b2 = ax_b.twinx()
    ax_b2.plot(
        diag["date"],
        diag["shrinkage"],
        color="#2E8B7A",
        linewidth=0.95,
        linestyle="--",
        alpha=0.85,
        label="LW optimal shrinkage $\\delta$",
    )
    ax_b2.set_ylabel("Shrinkage intensity $\\delta$", color="#2E8B7A")
    ax_b2.tick_params(axis="y", colors="#2E8B7A", labelsize=7.2)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.set_ylim(0.0, 1.0)

    lines1, labels1 = ax_b.get_legend_handles_labels()
    lines2, labels2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper right", fontsize=6.4)
    _add_panel_letter(ax_b, "b", x=-0.14, y=1.05)

    return _save_figure(fig, out_dir, "fig4_cost_and_covariance")


def plot_ff6_and_regimes(
    ff6_table: pd.DataFrame,
    vix_regime_table: pd.DataFrame,
    out_dir: Path,
) -> list[Path]:
    _apply_publication_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(180.0 * MM_TO_INCH, 78.0 * MM_TO_INCH),
        gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.32},
    )

    # Panel a: FF5 + UMD 因子暴露森林图（点估计 + 95% Newey-West HAC 置信区间）
    factors = ["mkt_rf", "smb", "hml", "rmw", "cma", "umd"]
    labels = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
    y_base = np.arange(len(factors))

    compare_strats = [
        ("Convex_QP_Ensemble", +0.16, "#1B4F72", "o", "Convex QP (LW + TC)"),
        ("Decile_Ensemble", -0.16, "#C8524C", "s", "Decile L/S (Ensemble)"),
    ]
    for strat_key, offset, color, marker, label in compare_strats:
        row = ff6_table[ff6_table["strategy"] == strat_key]
        if row.empty:
            continue
        r = row.iloc[0]
        betas = np.array([float(r[f"beta_{f}"]) for f in factors])
        tstats = np.array([float(r[f"tstat_{f}"]) for f in factors])
        ses = np.where(np.abs(tstats) > 1e-8, np.abs(betas / tstats), 0.0)
        ci95 = 1.96 * ses
        ax_a.errorbar(
            betas,
            y_base + offset,
            xerr=ci95,
            fmt=marker,
            color=color,
            ecolor=color,
            markersize=4.2,
            elinewidth=1.0,
            capsize=2.2,
            label=label,
        )

    ax_a.axvline(0.0, color="#222222", linewidth=0.7, linestyle="--")
    ax_a.set_yticks(y_base)
    ax_a.set_yticklabels(labels)
    ax_a.set_xlabel("FF5 + Momentum factor loading (95% Newey-West CI)")
    ax_a.legend(frameon=False, loc="lower right", fontsize=6.8)
    _style_axis(ax_a, y_grid=False, x_grid=True)
    _add_panel_letter(ax_a, "a", x=-0.16, y=1.05)

    # Panel b: VIX 波动率分状态夏普比率对比
    regimes = ["Low Vol (VIX < 16)", "Normal (16 <= VIX < 24)", "Stress (VIX >= 24)"]
    short_regimes = ["Low Vol\n(VIX < 16)", "Normal\n(16–24)", "High Stress\n(VIX >= 24)"]
    strats_show = ["Convex_QP_Ensemble", "HRP_Ensemble", "Decile_Ensemble", "SPY_Benchmark"]
    x = np.arange(len(regimes))
    width = 0.19

    for i, strat_key in enumerate(strats_show):
        sub = vix_regime_table[vix_regime_table["strategy"] == strat_key].set_index("regime")
        vals = [float(sub.loc[rg, "sharpe"]) if rg in sub.index else 0.0 for rg in regimes]
        st = STRATEGY_STYLE[strat_key]
        offset = (i - (len(strats_show) - 1) / 2.0) * width
        ax_b.bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=str(st["color"]),
            label=str(st["label"]),
            edgecolor="white",
            linewidth=0.3,
        )

    ax_b.axhline(0.0, color="#222222", linewidth=0.7)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(short_regimes)
    ax_b.set_ylabel("Annualized net Sharpe ratio")
    ax_b.legend(frameon=False, loc="upper right", fontsize=6.5, ncol=2)
    _style_axis(ax_b, y_grid=True)
    _add_panel_letter(ax_b, "b", x=-0.14, y=1.05)

    return _save_figure(fig, out_dir, "fig5_ff6_attribution_and_regimes")


def plot_overfitting_audit(
    pbo_result: dict[str, float | list[float]],
    dsr_table: pd.DataFrame,
    out_dir: Path,
) -> list[Path]:
    _apply_publication_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(180.0 * MM_TO_INCH, 74.0 * MM_TO_INCH),
        gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.30},
    )

    # Panel a: CSCV Logit 分布图
    logits = np.asarray(pbo_result["logits"], dtype=float)
    pbo_val = float(pbo_result["pbo"])
    bins = np.linspace(min(-3.0, float(np.min(logits)) - 0.2), max(3.0, float(np.max(logits)) + 0.2), 26)
    counts, edges = np.histogram(logits, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bar_colors = ["#C8524C" if c < 0.0 else "#2E8B7A" for c in centers]
    ax_a.bar(centers, counts, width=(edges[1] - edges[0]) * 0.92, color=bar_colors, alpha=0.85, edgecolor="white", linewidth=0.3)
    ax_a.axvline(0.0, color="#222222", linewidth=0.9, linestyle="--")
    ax_a.set_xlabel(r"OOS rank logit $\lambda_c = \ln(\bar{\omega}_c / (1 - \bar{\omega}_c))$")
    ax_a.set_ylabel("Probability density")
    ax_a.text(
        0.04,
        0.93,
        f"PBO = {pbo_val * 100:.1f}%\nN combos = {int(pbo_result['n_combinations'])}\nMedian logit = {float(pbo_result['median_logit']):.2f}",
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=7.0,
        bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.9, "pad": 3.0},
    )
    _style_axis(ax_a, y_grid=True)
    _add_panel_letter(ax_a, "a", x=-0.14, y=1.05)

    # Panel b: 全部试验策略的 Observed Sharpe vs Deflated Sharpe Ratio (DSR)
    df = dsr_table.sort_values("net_sharpe", ascending=True).reset_index(drop=True)
    sr_zero = float(df["sr_zero_annual"].iloc[0])
    y = np.arange(len(df))
    bar_c = ["#1B4F72" if v >= 0.90 else ("#D98A2B" if v >= 0.50 else "#A6ACAF") for v in df["dsr"]]
    ax_b.barh(y, df["net_sharpe"], color=bar_c, height=0.68, edgecolor="white", linewidth=0.25)
    ax_b.axvline(sr_zero, color="#C8524C", linewidth=1.0, linestyle="--", label=f"Null expected max SR* = {sr_zero:.2f}")
    ax_b.axvline(0.0, color="#222222", linewidth=0.6)

    for idx_row, row in df.iterrows():
        x_val = float(row["net_sharpe"])
        pad = 0.03 if x_val >= 0 else -0.03
        ha = "left" if x_val >= 0 else "right"
        ax_b.text(x_val + pad, idx_row, f"DSR={row['dsr']:.2f}", va="center", ha=ha, fontsize=6.0)

    ax_b.set_yticks(y)
    ax_b.set_yticklabels(df["trial_name"], fontsize=6.2)
    ax_b.set_xlabel("Annualized net Sharpe ratio")
    x_min, x_max = ax_b.get_xlim()
    ax_b.set_xlim(min(x_min - 0.15, -0.2), x_max + 0.38)
    ax_b.legend(frameon=False, loc="lower right", fontsize=6.6)
    _style_axis(ax_b, y_grid=False, x_grid=True)
    _add_panel_letter(ax_b, "b", x=-0.38, y=1.05)

    return _save_figure(fig, out_dir, "fig6_overfitting_audit")


def generate_all_figures(
    factor_summary: pd.DataFrame,
    factor_corr: pd.DataFrame,
    ic_series_map: dict[str, pd.Series],
    feature_importance: pd.DataFrame,
    backtest_results: dict[str, BacktestResult],
    spy_returns: pd.Series,
    tc_sensitivity: pd.DataFrame,
    cov_diagnostics: pd.DataFrame,
    ff6_table: pd.DataFrame,
    vix_regime_table: pd.DataFrame,
    pbo_result: dict[str, float | list[float]],
    dsr_table: pd.DataFrame,
    figures_dir: Path,
    forward_horizon: int = 21,
) -> list[Path]:
    saved: list[Path] = []
    saved.extend(plot_factor_diagnostics(factor_summary, factor_corr, figures_dir, forward_horizon=forward_horizon))
    saved.extend(plot_ml_horse_race(ic_series_map, feature_importance, figures_dir))
    saved.extend(plot_portfolio_performance(backtest_results, spy_returns, figures_dir))
    saved.extend(plot_cost_and_covariance(tc_sensitivity, cov_diagnostics, figures_dir))
    saved.extend(plot_ff6_and_regimes(ff6_table, vix_regime_table, figures_dir))
    saved.extend(plot_overfitting_audit(pbo_result, dsr_table, figures_dir))
    return saved
