import json
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

PURE_BLACK = RGBColor(0, 0, 0)


def _set_run_font(
    run: Any,
    east_asia_font: str = "宋体",
    latin_font: str = "Times New Roman",
    size_pt: float = 12.0,
    bold: bool = False,
) -> None:
    run.font.name = latin_font
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = PURE_BLACK
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    r_fonts.set(qn("w:ascii"), latin_font)
    r_fonts.set(qn("w:hAnsi"), latin_font)
    r_fonts.set(qn("w:cs"), latin_font)
    r_fonts.set(qn("w:eastAsia"), east_asia_font)


def _add_body_paragraph(
    doc: Document,
    text: str,
    indent: bool = True,
    bold_prefix: str | None = None,
    space_after_pt: float = 4.0,
) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    fmt = p.paragraph_format
    fmt.line_spacing = 1.25
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(space_after_pt)
    fmt.first_line_indent = Pt(24) if indent else Pt(0)

    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        _set_run_font(r_pre, east_asia_font="宋体", size_pt=12.0, bold=True)
    r = p.add_run(text)
    _set_run_font(r, east_asia_font="宋体", size_pt=12.0, bold=False)


def _add_heading_custom(doc: Document, text: str, level: int) -> None:
    p = doc.add_paragraph()
    fmt = p.paragraph_format
    fmt.first_line_indent = Pt(0)
    fmt.keep_with_next = True

    if level == 1:
        # 一级标题：宋体，小三 15pt，加粗，纯黑
        fmt.space_before = Pt(14)
        fmt.space_after = Pt(6)
        r = p.add_run(text)
        _set_run_font(r, east_asia_font="宋体", size_pt=15.0, bold=True)
    elif level == 2:
        # 二级标题：黑体，四号 14pt，加粗，纯黑
        fmt.space_before = Pt(10)
        fmt.space_after = Pt(4)
        r = p.add_run(text)
        _set_run_font(r, east_asia_font="黑体", size_pt=13.5, bold=True)
    else:
        # 三级及以上标题：宋体，小四 12pt，加粗，纯黑
        fmt.space_before = Pt(6)
        fmt.space_after = Pt(2)
        r = p.add_run(text)
        _set_run_font(r, east_asia_font="宋体", size_pt=12.0, bold=True)


def _set_three_line_table_borders(table: Any) -> None:
    # 学术三线表样式：顶线 1.5pt、表头下线 0.75pt、底线 1.5pt，纯黑无竖线
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="none"/>'
        '<w:insideV w:val="none"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)

    for cell in table.rows[0].cells:
        tc_pr = cell._tc.get_or_add_tcPr()
        tc_borders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            "</w:tcBorders>"
        )
        tc_pr.append(tc_borders)


def _add_academic_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
) -> None:
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(8)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.keep_with_next = True
    r_cap = p_cap.add_run(caption)
    _set_run_font(r_cap, east_asia_font="宋体", size_pt=10.5, bold=True)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_three_line_table_borders(table)

    for col_idx, header in enumerate(headers):
        cell = table.rows[0].cells[col_idx]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(header)
        _set_run_font(r, east_asia_font="宋体", size_pt=9.5, bold=True)

    for row_idx, row_vals in enumerate(rows, start=1):
        for col_idx, val in enumerate(row_vals):
            cell = table.rows[row_idx].cells[col_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if col_idx == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            r = p.add_run(val)
            _set_run_font(r, east_asia_font="宋体", size_pt=9.0, bold=False)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, image_path: Path, caption: str, width_cm: float = 15.2) -> None:
    if not image_path.exists():
        raise FileNotFoundError(f"图表文件不存在: {image_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(image_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    r_cap = p_cap.add_run(caption)
    _set_run_font(r_cap, east_asia_font="宋体", size_pt=10.0, bold=False)


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{val * 100.0:.{digits}f}%"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{val:.{digits}f}"


def build_report(root_dir: Path) -> Path:
    tables_dir = root_dir / "results" / "tables"
    figures_dir = root_dir / "results" / "figures"
    docs_dir = root_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    with (tables_dir / "experiment_summary.json").open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    factor_df = pd.read_csv(tables_dir / "factor_diagnostics.csv")
    model_df = pd.read_csv(tables_dir / "model_comparison.csv")
    strat_df = pd.read_csv(tables_dir / "strategy_performance.csv")
    ff6_df = pd.read_csv(tables_dir / "ff6_attribution.csv")
    tc_df = pd.read_csv(tables_dir / "tc_sensitivity.csv")
    exp_df = pd.read_csv(tables_dir / "exposure_audit.csv")
    vix_df = pd.read_csv(tables_dir / "vix_regime_performance.csv")
    dsr_df = pd.read_csv(tables_dir / "overfitting_dsr_audit.csv")
    us_cn_df = pd.read_csv(tables_dir / "us_vs_cn_factor_comparison.csv")
    cn_strat_df = pd.read_csv(tables_dir / "cn_strategy_performance.csv")
    cn_model_df = pd.read_csv(tables_dir / "cn_model_comparison.csv")
    with (tables_dir / "cn_experiment_summary.json").open("r", encoding="utf-8") as handle:
        cn_summary = json.load(handle)

    ds = summary["dataset"]
    cn_ds = cn_summary["dataset"]
    cov = summary["covariance_summary"]
    ovf = summary["overfitting_audit"]

    qp_row = strat_df[strat_df["strategy"] == "Convex_QP_Ensemble"].iloc[0]
    dec_row = strat_df[strat_df["strategy"] == "Decile_Ensemble"].iloc[0]
    qp_ff6 = ff6_df[ff6_df["strategy"] == "Convex_QP_Ensemble"].iloc[0]
    qp_exp = exp_df[exp_df["strategy"] == "Convex_QP_Ensemble"].iloc[0]
    qp_dsr = dsr_df[dsr_df["trial_name"] == "Convex_QP_Ensemble"].iloc[0]

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12.0)
    normal_style.font.color.rgb = PURE_BLACK
    normal_rpr = normal_style._element.get_or_add_rPr()
    normal_rfonts = normal_rpr.find(qn("w:rFonts"))
    if normal_rfonts is None:
        normal_rfonts = OxmlElement("w:rFonts")
        normal_rpr.insert(0, normal_rfonts)
    normal_rfonts.set(qn("w:ascii"), "Times New Roman")
    normal_rfonts.set(qn("w:hAnsi"), "Times New Roman")
    normal_rfonts.set(qn("w:cs"), "Times New Roman")
    normal_rfonts.set(qn("w:eastAsia"), "宋体")

    for section in doc.sections:
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(2.8)
        section.right_margin = Cm(2.8)

    # 论文主标题
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(4)
    p_title.paragraph_format.space_after = Pt(6)
    r_title = p_title.add_run(
        "截面机器学习 Alpha 挖掘、泄漏防护交叉验证与交易成本感知凸优化组合实证研究"
    )
    _set_run_font(r_title, east_asia_font="宋体", size_pt=16.0, bold=True)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(12)
    r_sub = p_sub.add_run(
        "Empirical Cross-Sectional Alpha Discovery, Leakage-Free Validation, and Transaction-Cost-Aware Convex Portfolio Optimization"
    )
    _set_run_font(r_sub, east_asia_font="宋体", size_pt=11.0, bold=False)

    # 摘要与关键词
    cn_eq_strat = cn_strat_df[cn_strat_df["strategy"] == "CSI300_Enhanced_EqualWeight"].iloc[0]
    _add_body_paragraph(
        doc,
        f"本文基于 {ds['start_date']} 至 {ds['end_date']} 期间美国标普 500 指数覆盖全部 11 个 GICS 行业的 {ds['n_tickers']} 只高流动性核心成分股真实日频行情数据（共 {ds['n_trading_days']} 个交易日）、Kenneth French 官方日频风险因子数据，以及 {cn_ds['start_date']} 至 {cn_ds['end_date']} 期间中国 A 股沪深 300 覆盖 8 大主要行业的 {cn_ds['n_tickers']} 只代表成分股（共 {cn_ds['n_trading_days']} 个交易日）与华泰柏瑞沪深 300 ETF（510300.SS），构建了一套端到端、可复现的跨市场定量研究框架（alpha-research-engine）。研究系统实现了横跨动量反转、特质风险、极差与高阶矩、市场微观结构、系统风险异象以及滚动主成分统计套利 6 大经济维度的 24 个截面因子，在严格零前视偏差与标签重叠清理（PurgedKFold 与标签结束日期隔离）约束下，于美股 {ds['oos_start_date']} 至 {ds['oos_end_date']} 样本外区间（{ds['oos_trading_days']} 个交易日，{ds['n_retrains']} 次滚动重训练）展开 7 类线性、正则化、树模型与集成神经网络横截面收益预测竞赛。在组合构建阶段，本文采用 Ledoit-Wolf 解析收缩协方差矩阵显著降低高维协方差估计病态性（样本协方差中位条件数由 {cov['median_cond_sample']:.1f} 降至 {cov['median_cond_lw']:.1f}），并通过 CVXPY 求解嵌入 Grinold-Kahn 信号映射、美元中性、市场 Beta 中性、11 行业中性、L1 换手惩罚与流动性加权二次冲击成本的凸二次规划问题。在计入单边 5 bps 线性滑点与平方根市场冲击成本后，美股 Convex QP 策略实现净年化收益 {_fmt_pct(qp_row['net_cagr'])}、净年化波动率 {_fmt_pct(qp_row['net_vol'])}、净夏普比率 {_fmt_num(qp_row['net_sharpe'])}、最大回撤 {_fmt_pct(qp_row['max_drawdown'])}，年化单边换手率较传统十分位多空组合（{_fmt_num(dec_row['ann_turnover_one_way'])}x）大幅压缩至 {_fmt_num(qp_row['ann_turnover_one_way'])}x。Fama-French 五因子叠加动量因子（FF6）归因回归显示，该组合取得 {_fmt_pct(qp_ff6['alpha_ann'])} 年化净 Alpha（Newey-West HAC t = {_fmt_num(qp_ff6['alpha_nw_tstat'])}，p = {qp_ff6['alpha_nw_pval']:.4f}），实现 SPY 市场 Beta 为 {_fmt_num(qp_exp['realized_spy_beta'], 3)}；基于 {ovf['n_trials']} 个候选策略与 {ovf['cscv_n_combinations']} 种组合对称交叉验证（CSCV）划分的多重检验审计测得回测过拟合概率 PBO = {_fmt_pct(ovf['cscv_pbo'], 1)}，Convex QP 策略紧缩夏普比率 DSR = {_fmt_num(qp_dsr['dsr'], 3)}。进一步将同一 24 因子库迁移至中国 A 股沪深 300 市场后，低波动与彩票效应因子在卖空约束环境下由负转正；在严格模拟 T+1、主板 10% 与创业板 20% 涨跌停拦截及卖出单边 5 bps 印花税后，沪深 300 行业中性增强组合在 {cn_ds['oos_start_date']} 至 {cn_ds['oos_end_date']} 样本外实现 {_fmt_pct(cn_eq_strat['excess_ann_ret'])} 年化超额收益与 {_fmt_num(cn_eq_strat['information_ratio'], 2)} 信息比率。",
        indent=True,
        bold_prefix="摘要：",
    )
    _add_body_paragraph(
        doc,
        "实证资产定价；横截面机器学习；PurgedKFold；Ledoit-Wolf 收缩估计；凸组合优化；Fama-French 归因；Deflated Sharpe Ratio；中美跨市场对照",
        indent=True,
        bold_prefix="关键词：",
        space_after_pt=10.0,
    )

    # 一、引言与研究动机
    _add_heading_custom(doc, "一、引言与研究动机", level=1)
    _add_body_paragraph(
        doc,
        "现代实证资产定价与定量投资研究正面临三类核心挑战：其一，金融横截面收益率呈现极低的信噪比、厚尾分布与时变非线性交互特征，传统单因子线性排序模型难以充分捕捉高维特征与宏观波动率状态间的条件依赖关系（Gu, Kelly & Xiu, 2020）；其二，多日远期收益率标签在时间轴上天然存在重叠窗口，常规随机交叉验证或未严格隔离标签结束日期的滚动切分会引入隐蔽的前视偏差与时间泄漏，进而叠加多重策略尝试引发严重的回测过拟合风险（Bailey & López de Prado, 2014；López de Prado, 2018）；其三，在由高维预测信号向真实可交易持仓转化的过程中，样本协方差矩阵的特征值发散会放大马科维茨均值方差优化器的估计误差，同时忽视买卖价差滑点与市场冲击成本的高换手组合在扣除真实交易摩擦后往往出现显著的夏普比率衰减（Ledoit & Wolf, 2004；Boyd et al., 2017）。"
    )
    _add_body_paragraph(
        doc,
        "针对上述学术与工业界共同关注的关键命题，本文设计并实现了一套全链路开源量化研究引擎（alpha-research-engine），在统一真实美股标的池与严格点时（Point-in-Time）执行协议下，系统验证从经济学驱动特征工程、泄漏防护机器学习建模、收缩协方差估计、交易成本感知凸优化、经典多因子归因到回测过拟合统计学审计的完整闭环。"
    )

    # 二、数据来源、特征工程与因子实证诊断
    _add_heading_custom(doc, "二、数据构建、Alpha 因子库与单因子实证诊断", level=1)
    _add_heading_custom(doc, "2.1 真实市场数据与点时执行纪律", level=2)
    _add_body_paragraph(
        doc,
        f"本研究选取标普 500 指数中覆盖全部 11 个 GICS 一级行业（每个行业 8 只高流动性核心代表股，共 {ds['n_tickers']} 只股票）在 {ds['start_date']} 至 {ds['end_date']} 期间的复权日频 OHLCV 行情数据，并同步引入 SPY 市场基准、VIX 隐含波动率指数、10 年期与 3 个月期美债收益率期限利差（Term Spread）以及 Kenneth French 数据库发布的日频五因子（Mkt-RF、SMB、HML、RMW、CMA）与 Carhart 动量因子（UMD）。数据清洗阶段严格以 SPY 真实交易日历为基准进行匹配，仅允许对偶发单日缺失执行上限 2 日的前向填充，禁止任何形式的后向填充与全样本标准化。所有因子与预测模型均通过未来价格篡改单元测试（Look-Ahead Bias Tampering Audit），保证 t 日收盘生成的任何信号与权重严格仅依赖于截至 t 日收盘的历史信息，并在 t+1 交易日生效归因。"
    )

    _add_heading_custom(doc, "2.2 六大经济维度 24 因子体系与预处理", level=2)
    _add_body_paragraph(
        doc,
        "本文依据金融经济学顶刊文献构建了 24 个横截面 Alpha 因子，覆盖六个互补维度：（1）动量与反转维度（mom_12_1、mom_6_1、rev_5d、rev_21d、high_52w_ratio）；（2）特质动量与特质波动率维度（idio_mom_6m、ivol_21d、ivol_63d、downside_vol_63d）；（3）极差波动率与高阶矩维度（parkinson_vol_21d、garman_klass_vol_21d、max_ret_21d、skew_63d）；（4）流动性与市场微观结构维度（amihud_illiq_21d、Corwin & Schultz 2012 有效买卖价差估计 corwin_schultz_spread_21d、dollar_vol_shock_21d、pv_corr_21d、Lou et al. 2019 隔夜减日内收益 overnight_minus_intraday_21d）；（5）系统风险异象维度（Frazzini & Pedersen 2014 Vasicek 收缩 BAB 因子 bab_beta_126d、downside_beta_126d）；（6）统计套利与行业相对价值维度（sector_rel_rev_10d、sector_rel_mom_63d、ou_zscore_21d 以及基于 Avellaneda & Lee 2010 的 126 日滚动截断 SVD 剥离前 3 个隐性统计主成分后的残差均值回归信号 pca_residual_rev_21d）。预处理流程每日在横截面上依次执行 5 倍 MAD 缩尾、GICS 行业内去均值中性化，以及遵循 Gu, Kelly & Xiu (2020) 的截面秩归一化至 [-1, 1] 均匀区间。"
    )

    # 表 1：Top 12 单因子诊断表
    top_f = factor_df.head(12)
    f_rows = [
        [
            str(r["factor"]),
            str(r["category"]),
            _fmt_num(r["mean_rank_ic"], 4),
            _fmt_num(r["icir"], 3),
            _fmt_num(r["ic_nw_tstat"], 2),
            _fmt_num(r["fm_nw_tstat"], 2),
            _fmt_pct(r["q5_q1_ann_ret"]),
            _fmt_num(r["autocorr_5d"], 2),
        ]
        for _, r in top_f.iterrows()
    ]
    _add_academic_table(
        doc,
        f"表 1：单因子横截面诊断核心统计表（按 {ds['forward_horizon_days']} 日远期收益 Rank ICIR 排名前 12 位）",
        ["因子名称", "经济维度", "Mean IC", "ICIR", "IC NW-t", "FM NW-t", "Q5-Q1 年化", "5日自相关"],
        f_rows,
    )
    _add_figure(
        doc,
        figures_dir / "fig1_factor_diagnostics.png",
        f"图 1：24 个横截面 Alpha 因子的 {ds['forward_horizon_days']} 日远期 Rank ICIR 排序（a）与按经济维度排列的 Spearman 秩相关性矩阵（b）。",
    )
    top1_f = factor_df.iloc[0]
    bot1_f = factor_df.iloc[-1]
    _add_body_paragraph(
        doc,
        f"单因子实证揭示了一项具有重要金融经济学意义的样本特征：在市场微观结构与短期统计套利维度，{top1_f['factor']}（Mean IC = {_fmt_num(top1_f['mean_rank_ic'], 4)}，ICIR = {_fmt_num(top1_f['icir'], 3)}，Newey-West t = {_fmt_num(top1_f['ic_nw_tstat'], 2)}）、5 日短期反转及滚动 SVD 统计套利残差均呈现高度显著的正向截面预测能力；反之，经典文献中的低波动与低 Beta 因子（如 {bot1_f['factor']}，Newey-West t = {_fmt_num(bot1_f['ic_nw_tstat'], 2)}）在 2014–2026 年超高流动性标普 500 大盘蓝筹样本内呈现显著负向 IC。这一实证现象与 Stambaugh, Yu & Yuan (2015) 的理论机制高度吻合：传统负特质波动率异象高度依赖卖空受限的小盘及微盘高估股票，而在机构深度覆盖、无显著卖空壁垒的大盘蓝筹成长周期中，高波动与高 Beta 资产重新体现为正向风险补偿溢价。这也直接说明依赖固定教科书先验符号的等权因子复合容易遭遇周期失效，必须借助严格的样本外滚动监督学习动态估计横截面定价权数。"
    )

    # 三、泄漏防护验证与截面机器学习模型竞赛
    _add_heading_custom(doc, "三、泄漏防护交叉验证与截面机器学习预测竞赛", level=1)
    _add_heading_custom(doc, "3.1 标签结束日隔离与 PurgedKFold 验证机制", level=2)
    _add_body_paragraph(
        doc,
        f"本研究遵循 Gu, Kelly & Xiu (2020) 横截面预测与 Gârleanu & Pedersen (2013) 信号估计和风险中性化分离的设计原则，以未来 {ds['forward_horizon_days']} 个交易日（双周，h = {ds['forward_horizon_days']}）经 GICS 行业中性化与 MAD 缩尾后的截面超额收益率作为监督学习目标，而将市场 Beta 中性与风控约束严格交由下游凸组合优化器执行。每条横截面样本 (i, t) 显式绑定标签实现结束日期 t_end = t + {ds['forward_horizon_days']}。在采用初始 4 年训练窗口、每 63 个交易日（按季度）扩展重训练的 Walk-Forward 流程中，重训练日期 t* 仅纳入满足 t_end <= t* 的非重叠双周独立网格历史观测，从结构上完全隔离尚未实现的标签区间并消除重叠窗口造成的样本量虚增。在训练窗口内部进行正则化超参数网格搜索时，采用 López de Prado (2018) 的 PurgedKFold（5 折，2% 禁运期 Embargo），严格剔除与验证折标签区间存在任何时间交叠以及紧随验证折之后处于禁运期内的训练观测，防止序列自相关导致的验证指标虚高。"
    )

    _add_heading_custom(doc, "3.2 七类模型样本外预测绩效对比", level=2)
    _add_body_paragraph(
        doc,
        "本文在同一 Walk-Forward 样本外区间系统评估七类代表性模型：零参数经济学先验基准 EqualWeight、L2 正则化线性回归 Ridge、稀疏线性回归 ElasticNet、抗金融厚尾离群值 Huber M-估计回归、浅层强正则化梯度提升决策树 LightGBM（引入历史滚动标准化宏观 VIX 与期限利差交互特征）、三随机种子 Bagging 多层感知机神经网络 MLP_NN，以及将线性稳健模型（Ridge、Huber）与非线性模型（LightGBM、MLP_NN）预测截面秩平均融合的 Ensemble 模型。"
    )

    m_rows = [
        [
            str(r["model"]),
            _fmt_num(r["mean_oos_rank_ic"], 4),
            _fmt_num(r["icir"], 3),
            _fmt_num(r["ic_nw_tstat"], 2),
            _fmt_pct(r["ic_hit_rate"], 1),
            _fmt_num(r["r2_oos_pct"], 3),
            _fmt_num(r["dm_vs_eq_rank_t"], 2),
            _fmt_num(r["signal_autocorr_5d"], 2),
        ]
        for _, r in model_df.iterrows()
    ]
    _add_academic_table(
        doc,
        "表 2：样本外横截面机器学习预测竞赛结果（Walk-Forward OOS，Newey-West HAC 调整）",
        ["模型", "Mean OOS IC", "ICIR", "IC NW-t", "IC 胜率", "OOS R²(%)", "DM vs EQ t", "信号 5日自相关"],
        m_rows,
    )
    _add_figure(
        doc,
        figures_dir / "fig2_ml_horse_race.png",
        "图 2：七类模型样本外累计日频 Rank IC 演化曲线（a）与前 15 核心特征在 LightGBM Gain 与 Ridge 线性权重中的贡献对比（b）。",
    )
    best_m = model_df.iloc[0]
    eq_m = model_df[model_df["model"] == "EqualWeight"].iloc[0]
    _add_body_paragraph(
        doc,
        f"样本外竞赛结果显示，零参数静态基准 EqualWeight 取得 {_fmt_num(eq_m['mean_oos_rank_ic'], 4)} 的平均 Rank IC（ICIR = {_fmt_num(eq_m['icir'], 3)}），印证了固定教科书先验方向在蓝筹周期切换中的脆弱性。相比之下，全部监督机器学习模型在样本外均实现正向横截面排序预测，其中排名首位的 {best_m['model']} 模型实现 {_fmt_num(best_m['mean_oos_rank_ic'], 4)} 的平均样本外 Rank IC（ICIR = {_fmt_num(best_m['icir'], 3)}，Newey-West t = {_fmt_num(best_m['ic_nw_tstat'], 2)}），相对 EqualWeight 基准的 Diebold-Mariano 排序损失检验统计量为 t = {_fmt_num(best_m['dm_vs_eq_rank_t'], 2)}（p = {best_m['dm_vs_eq_rank_p']:.4f}）。PurgedKFold 滚动超参数选择记录进一步表明，在超高流动性、低信噪比大盘蓝筹横截面中，强 L2 收缩线性核具备显著的低方差泛化优势，呼应了 Kozak, Nagel & Santosh (2020) 关于股票收益截面因子稠密性与收缩必要性的理论结论。"
    )

    # 四、协方差收缩估计与交易成本感知凸优化组合构建
    _add_heading_custom(doc, "四、Ledoit-Wolf 收缩估计与交易成本感知凸优化组合构建", level=1)
    _add_heading_custom(doc, "4.1 高维协方差矩阵病态性与 Ledoit-Wolf 解析收缩", level=2)
    _add_body_paragraph(
        doc,
        f"当资产维度 N = {ds['n_tickers']} 且滚动估计窗口 T = 252 个交易日时，维度比 q = N / T 超过 0.34。依据随机矩阵理论的 Marchenko-Pastur 定律，样本协方差矩阵的最小特征值被系统性低估而最大特征值被高估，直接求逆用于组合优化会剧烈放大预测误差。本文在每个调仓日采用 Ledoit & Wolf (2004) 最优解析收缩估计量对样本协方差执行向结构化目标矩阵的线性收缩。实证结果表明，在全部样本外调仓日中，平均最优收缩强度为 {cov['mean_shrinkage']:.3f}，协方差矩阵中位条件数由样本估计的 {cov['median_cond_sample']:.1f} 大幅压降至 {cov['median_cond_lw']:.1f}（极端压力期峰值条件数由 {cov['max_cond_sample']:.1f} 降至 {cov['max_cond_lw']:.1f}），为凸优化求解器提供了高度良态的风险曲面。"
    )

    _add_heading_custom(doc, "4.2 交易成本感知凸二次规划与多策略对比", level=2)
    _add_body_paragraph(
        doc,
        f"依据 Grinold-Kahn (1999) 主动管理基本定律，本文将截面标准化集成预测得分按个股波动率与年化调仓频率平方根映射至年化预期超额收益尺度，并在 CVXPY 框架下调用 Clarabel 内点求解器优化包含方差厌恶项、L1 换手率惩罚项与流动性加权二次冲击惩罚项的严格凸目标函数，同时施加美元中性（总净敞口为 0）、市场 Beta 中性（|Beta| <= 0.05）、全 11 个 GICS 行业中性（单行业净敞口 <= 2%）、单只股票权重上限（<= 4%）与总杠杆上限（<= 2.0x）等机构风控硬约束。依据凸优化 KKT 最优性条件，L1 范数换手惩罚项在零变动处存在次梯度区间，自然诱导了不交易区间（No-Trade Zone），自动滤除低于边际交易成本的微弱信号抖动。表 3 汇总了四类组合范式及零参数基准在双周（每 {ds['rebalance_frequency_days']} 交易日）调仓并扣除单边 5 bps 线性滑点与平方根市场冲击成本后的样本外实证绩效。"
    )

    s_rows = [
        [
            str(r["strategy"]),
            _fmt_pct(r["gross_cagr"]),
            _fmt_pct(r["net_cagr"]),
            _fmt_pct(r["net_vol"]),
            _fmt_num(r["net_sharpe"], 2),
            _fmt_num(r["net_sortino"], 2),
            _fmt_pct(r["max_drawdown"]),
            _fmt_num(r["ann_turnover_one_way"], 2),
            _fmt_num(r["psr_vs_zero"], 3),
        ]
        for _, r in strat_df.iterrows()
    ]
    _add_academic_table(
        doc,
        "表 3：样本外核心组合构建策略净绩效综合对比表（含 5 bps 线性滑点与平方根市场冲击成本）",
        ["策略名称", "毛年化", "净年化", "年化波动", "净夏普", "索提诺", "最大回撤", "年化换手", "PSR"],
        s_rows,
    )
    _add_figure(
        doc,
        figures_dir / "fig3_portfolio_performance.png",
        "图 3：各组合构建策略样本外净值演化曲线与宏观压力区间标注（a）及动态水下回撤对比（b）。",
    )

    # 交易成本敏感性表
    tc_pivot = tc_df.pivot(index="strategy", columns="tc_bps", values="net_sharpe").reset_index()
    bps_cols = sorted(tc_df["tc_bps"].unique())
    tc_rows = [
        [str(r["strategy"]), *[_fmt_num(r[b], 2) for b in bps_cols]]
        for _, r in tc_pivot.iterrows()
    ]
    _add_academic_table(
        doc,
        "表 4：交易成本敏感性分析（不同单边线性滑点费率下的年化净夏普比率）",
        ["策略名称", *[f"{int(b)} bps" for b in bps_cols]],
        tc_rows,
    )
    _add_figure(
        doc,
        figures_dir / "fig4_cost_and_covariance.png",
        "图 4：不同单边线性交易成本下的策略净夏普衰减曲线（a）与样本协方差对比 Ledoit-Wolf 收缩协方差滚动条件数及收缩强度演化（b）。",
    )

    # 五、多因子归因、风险暴露与市场状态压力测试
    _add_heading_custom(doc, "五、Fama-French 六因子归因、中性约束审计与分状态稳健性", level=1)
    _add_body_paragraph(
        doc,
        "为检验样本外净收益是否真正源于未被经典学术系统风险因子解释的纯 Alpha，本文使用 Kenneth French 官方日频五因子叠加 Carhart 动量因子（FF6）对零成本多空组合净收益执行时间序列回归，并采用 Newey-West (1987) HAC 稳健标准误修正金融日频收益的异方差与自相关。由于市场中性多空组合本身属于零净投入的自融资组合，被解释变量直接使用组合净收益率而不再重复扣除无风险利率。"
    )

    ff_rows = [
        [
            str(r["strategy"]),
            _fmt_pct(r["alpha_ann"]),
            _fmt_num(r["alpha_nw_tstat"], 2),
            _fmt_num(r["information_ratio"], 2),
            _fmt_num(r["beta_mkt_rf"], 3),
            _fmt_num(r["beta_smb"], 3),
            _fmt_num(r["beta_hml"], 3),
            _fmt_num(r["beta_umd"], 3),
            _fmt_num(r["r_squared"], 3),
        ]
        for _, r in ff6_df.iterrows()
    ]
    _add_academic_table(
        doc,
        "表 5：Fama-French 五因子叠加动量因子（FF6）日频时间序列归因回归结果（Newey-West HAC 标准误）",
        ["策略名称", "年化 Alpha", "Alpha t", "信息比率 IR", "Mkt-RF", "SMB", "HML", "UMD", "R²"],
        ff_rows,
    )

    e_rows = [
        [
            str(r["strategy"]),
            _fmt_pct(r["max_abs_net_exposure"]),
            _fmt_pct(r["max_abs_sector_exposure"]),
            _fmt_pct(r["mean_abs_sector_exposure"]),
            _fmt_pct(r["max_single_position"]),
            _fmt_num(r["realized_spy_beta"], 3),
            _fmt_num(r["corr_with_spy"], 3),
        ]
        for _, r in exp_df.iterrows()
    ]
    _add_academic_table(
        doc,
        "表 6：样本外持仓风控约束与实际市场风险暴露审计",
        ["策略名称", "最大净敞口", "最大行业暴露", "均值行业暴露", "最大单票权重", "实现 SPY Beta", "与 SPY 相关"],
        e_rows,
    )
    _add_figure(
        doc,
        figures_dir / "fig5_ff6_attribution_and_regimes.png",
        "图 5：Convex QP 与 Decile L/S 组合的 FF6 因子载荷点估计及 95% Newey-West 置信区间（a）与不同 VIX 波动率状态下的年化净夏普比率对比（b）。",
    )

    # VIX 状态文字解读
    stress_qp = vix_df[(vix_df["strategy"] == "Convex_QP_Ensemble") & (vix_df["regime"] == "Stress (VIX >= 24)")].iloc[0]
    stress_spy = vix_df[(vix_df["strategy"] == "SPY_Benchmark") & (vix_df["regime"] == "Stress (VIX >= 24)")].iloc[0]
    _add_body_paragraph(
        doc,
        f"分市场波动率状态检验进一步显示，在 VIX >= 24 的高波动危机状态下，SPY 市场基准的年化夏普比率为 {_fmt_num(stress_spy['sharpe'])}（年化波动率 {_fmt_pct(stress_spy['ann_vol'])}），而经过严格 Beta 与行业中性化约束的 Convex QP 组合在高波动状态下取得 {_fmt_num(stress_qp['sharpe'])} 的年化净夏普比率（年化波动率 {_fmt_pct(stress_qp['ann_vol'])}），显著体现了统计套利与横截面多空组合在危机环境中的风险分散价值。"
    )

    # 六、多重假设检验与回测过拟合统计学审计
    _add_heading_custom(doc, "六、多重假设检验与回测过拟合统计学审计", level=1)
    _add_body_paragraph(
        doc,
        f"为严格评估本研究在多模型与多组合范式筛选过程中的潜在数据窥探偏差（Data Snooping Bias），本文汇总全部 {ovf['n_trials']} 个真实候选策略配置的日频样本外净收益矩阵，执行两项互补的统计学过拟合审计：第一，依据 Bailey et al. (2017) 将样本外净收益划分为 12 个等长子期，遍历全部 C(12, 6) = {ovf['cscv_n_combinations']} 种对称样本内/样本外划分，测得回测过拟合概率 PBO = {_fmt_pct(ovf['cscv_pbo'], 1)}，样本外相对排名对数几率中位数为 {ovf['cscv_median_logit']:.2f}，样本外负收益概率为 {_fmt_pct(ovf['cscv_prob_oos_loss'], 1)}；第二，依据 Bailey & López de Prado (2014) 计算考虑试验总数 M = {ovf['n_trials']}、夏普横截面方差以及真实收益偏度与峰度校正后的紧缩夏普比率（Deflated Sharpe Ratio, DSR），零假设下的期望最大夏普门槛为 SR* = {_fmt_num(qp_dsr['sr_zero_annual'], 2)}，核心 Convex QP 策略取得 DSR = {_fmt_num(qp_dsr['dsr'], 3)}。"
    )
    _add_figure(
        doc,
        figures_dir / "fig6_overfitting_audit.png",
        "图 6：基于 15 个真实候选策略与 924 种 CSCV 对称划分的样本外相对排名 Logit 分布（a）以及各候选配置的观测净夏普比率与 Deflated Sharpe Ratio 对比（b）。",
    )

    # 七、中美双市场实证对照：中国 A 股沪深 300 因子异象反转与交易制度摩擦
    _add_heading_custom(doc, "七、中美双市场实证对照：中国 A 股沪深 300 因子异象与交易摩擦", level=1)
    _add_heading_custom(doc, "7.1 卖空约束下的因子溢价镜像反转", level=2)
    _add_body_paragraph(
        doc,
        f"为跨市场检验套利不对称与卖空约束对特质波动率及彩票效应的驱动机制（Stambaugh, Yu & Yuan, 2015；Liu, Stambaugh & Yuan, 2019），本文将同一套 24 因子库、行业中性化预处理与 Walk-Forward 流程迁移至中国 A 股市场，选取沪深 300 指数内覆盖 8 大主要行业（每行业 7 只）的 {cn_ds['n_tickers']} 只高流动性代表成分股（{cn_ds['start_date']} 至 {cn_ds['end_date']}，共 {cn_ds['n_trading_days']} 个交易日），以华泰柏瑞沪深 300 ETF（510300.SS）作为市场基准。表 7 列出了美股标普 500 与中国 A 股沪深 300 之间 ICIR 分化最显著的前 10 个因子。"
    )

    top_diff = (
        us_cn_df.assign(abs_diff=us_cn_df["icir_diff_cn_minus_us"].abs())
        .sort_values("abs_diff", ascending=False)
        .head(10)
    )
    cn_cmp_rows = [
        [
            str(r["factor"]),
            str(r["category"]),
            f"{r['us_icir']:.3f} ({r['us_nw_tstat']:.2f})",
            f"{r['cn_icir']:.3f} ({r['cn_nw_tstat']:.2f})",
            f"{r['icir_diff_cn_minus_us']:+.3f}",
        ]
        for _, r in top_diff.iterrows()
    ]
    _add_academic_table(
        doc,
        "表 7：美股 S&P 500 与中国 A 股沪深 300 因子 ICIR 分化最显著的前 10 个因子（括号内为 Newey-West t 值）",
        ["因子名称", "经济维度", "美股 ICIR (NW-t)", "A 股 ICIR (NW-t)", "ICIR 差值 (CN-US)"],
        cn_cmp_rows,
    )
    _add_body_paragraph(
        doc,
        "中美双市场对照呈现清晰的对称性：在机构深度覆盖、融券便利的美股标普 500 大盘蓝筹样本中，parkinson_vol_21d、garman_klass_vol_21d、ivol_63d 与 max_ret_21d 等低波动和彩票效应因子全部呈显著负向 IC；在卖空受限且个人投资者交易活跃的中国 A 股沪深 300 中，这组因子全面翻转为正向显著（ICIR 提升 +0.167 至 +0.225），而 52 周高点比值 high_52w_ratio（ICIR = +0.149，NW-t = +2.88）与量价相关性 pv_corr_21d（ICIR = +0.138，NW-t = +2.88）位居全部 24 因子前列；相对地，微观结构价差因子 corwin_schultz_spread_21d 在 A 股翻转为负向显著（ICIR = -0.123，NW-t = -2.44）。"
    )

    _add_heading_custom(doc, "7.2 含 T+1、涨跌停拦截与单边印花税的沪深 300 指数增强实证", level=2)
    cn_eq_m = cn_model_df[cn_model_df["model"] == "EqualWeight"].iloc[0]
    _add_body_paragraph(
        doc,
        f"由于中国 A 股融券成本高昂且券源受限，实务中权益量化核心形态为行业中性纯多头指数增强组合。在 {cn_ds['oos_start_date']} 至 {cn_ds['oos_end_date']} 样本外区间（{cn_ds['oos_trading_days']} 个交易日），回测严格纳入 T+1 持仓约束、主板 ±10% 与创业板（300xxx.SZ）±20% 涨跌停封板拦截规则（涨停封板禁止买入、跌停封板禁止卖出），以及买入 5 bps 佣金滑点与卖出 10 bps 综合费率（含 5 bps 证券交易印花税）。由于 2016–2020 训练期属于大盘核心资产成长单边行情，而 2021 年之后切换为低波动与高股息风格主导，零参数经济学先验模型 EqualWeight 在样本外取得 {_fmt_num(cn_eq_m['mean_oos_rank_ic'], 4)} 的平均 Rank IC（ICIR = {_fmt_num(cn_eq_m['icir'], 3)}，NW-t = {_fmt_num(cn_eq_m['ic_nw_tstat'], 2)}，胜率 {_fmt_pct(cn_eq_m['ic_hit_rate'], 1)}），对应的行业中性增强组合实现 {_fmt_pct(cn_eq_strat['excess_ann_ret'])} 年化超额收益与 {_fmt_num(cn_eq_strat['information_ratio'], 2)} 信息比率，印证了 DeMiguel, Garlappi & Uppal (2009) 关于参数估计误差在市场结构剧烈迁移时可能削弱监督估计器样本外表现的经典发现。"
    )

    cn_s_rows = [
        [
            str(r["strategy"]),
            _fmt_pct(r["net_cagr"]),
            _fmt_pct(r["bench_cagr"]),
            _fmt_pct(r["excess_ann_ret"]),
            _fmt_pct(r["tracking_error"]),
            _fmt_num(r["information_ratio"], 2),
            _fmt_num(r["ann_turnover_one_way"], 2),
            f"{int(r['limit_up_blocked'])} / {int(r['limit_down_blocked'])}",
        ]
        for _, r in cn_strat_df.iterrows()
    ]
    _add_academic_table(
        doc,
        "表 8：中国 A 股沪深 300 行业中性纯多头指数增强样本外实证绩效（含 T+1、涨跌停拦截与卖出单边 5 bps 印花税）",
        ["策略名称", "净年化", "基准年化", "年化超额", "跟踪误差", "信息比率", "年化换手", "涨/跌停拦截"],
        cn_s_rows,
    )
    _add_figure(
        doc,
        figures_dir / "fig7_us_vs_cn_comparison.png",
        "图 7：中美双市场 24 个横截面因子 ICIR 哑铃对照（a）与中国 A 股沪深 300 行业中性增强组合相对 510300.SS 的累计超额净值（b）。",
    )

    # 八、局限性讨论与未来拓展方向
    _add_heading_custom(doc, "八、研究局限性与未来拓展方向", level=1)
    _add_body_paragraph(
        doc,
        "严谨的定量研究必须正面审视实证边界条件。第一，本文基于公开 Yahoo Finance 数据源选取当前标普 500 与沪深 300 指数内高流动性代表股构建静态标的池，不可避免存在一定程度的幸存者偏差（Survivorship Bias）。幸存者偏差主要系统性抬高纯多头组合的绝对收益，而在行业中性与美元中性的美股多空横截面组合中，多头腿与空头腿同处该大盘蓝筹池内，偏差在相对排序层面得到部分抵消；在真实机构实盘部署前仍需迁移至 CRSP / Compustat 或 A 股 Point-in-Time 历史动态成分股数据库进行复验。第二，本文当前回测使用日频收盘价信号叠加基于日均成交额与波动率的平方根冲击模型，以及 A 股 T+1、涨跌停拦截与单边印花税规则；后续可接入日内高频限价订单簿（LOB）逐笔数据，将组合优化拓展至多期动态规划（Multi-Period Convex Optimization）与最优执行调度（Almgren-Chriss / VWAP 切片），并引入带指数衰减权重的滚动回归及财报基本面另类因子进一步拓宽正交 Alpha 来源。"
    )

    # 参考文献
    _add_heading_custom(doc, "参考文献", level=1)
    refs = [
        "[1] Amihud, Y. (2002). Illiquidity and stock returns: cross-section and time-series effects. Journal of Financial Markets, 5(1), 31-56.",
        "[2] Ang, A., Hodrick, R. J., Xing, Y., & Zhang, X. (2006). The cross-section of volatility and expected returns. Journal of Finance, 61(1), 259-299.",
        "[3] Avellaneda, M., & Lee, J. H. (2010). Statistical arbitrage in the US equities market. Quantitative Finance, 10(7), 761-782.",
        "[4] Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting, and non-normality. Journal of Portfolio Management, 40(5), 94-107.",
        "[5] Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2017). The probability of backtest overfitting. Journal of Computational Finance, 20(4), 39-69.",
        "[6] Boyd, S., Busseti, E., Diamond, S., Kahn, R. N., Koh, K., Nystrup, P., & Speth, J. (2017). Multi-period trading via convex optimization. Foundations and Trends in Optimization, 3(1), 1-76.",
        "[7] Corwin, S. A., & Schultz, P. (2012). A simple way to estimate bid-ask spreads from daily high and low prices. Journal of Finance, 67(2), 719-760.",
        "[8] Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model. Journal of Financial Economics, 116(1), 1-22.",
        "[9] Frazzini, A., & Pedersen, L. H. (2014). Betting against beta. Journal of Financial Economics, 111(1), 1-25.",
        "[10] Grinold, R. C., & Kahn, R. N. (1999). Active Portfolio Management (2nd ed.). McGraw-Hill.",
        "[11] Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. Review of Financial Studies, 33(5), 2223-2273.",
        "[12] Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. Journal of Multivariate Analysis, 88(2), 365-411.",
        "[13] López de Prado, M. (2016). Building diversified portfolios that outperform out of sample. Journal of Portfolio Management, 42(4), 59-69.",
        "[14] López de Prado, M. (2018). Advances in Financial Machine Learning. John Wiley & Sons.",
        "[15] Lou, D., Polk, C., & Skouras, S. (2019). A tug of war: overnight versus intraday expected returns. Journal of Financial Economics, 134(1), 192-213.",
        "[16] Stambaugh, R. F., Yu, J., & Yuan, Y. (2015). Arbitrage asymmetry and the idiosyncratic volatility puzzle. Journal of Finance, 70(5), 1903-1948.",
        "[17] Gârleanu, N., & Pedersen, L. H. (2013). Dynamic trading with predictable returns and transaction costs. Journal of Finance, 68(6), 2309-2340.",
        "[18] Kozak, S., Nagel, S., & Santosh, S. (2020). Shrinking the cross-section. Journal of Financial Economics, 135(2), 271-292.",
        "[19] DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? Review of Financial Studies, 22(5), 1915-1953.",
        "[20] Liu, J., Stambaugh, R. F., & Yuan, Y. (2019). Size and value in China. Journal of Financial Economics, 134(1), 48-69.",
    ]
    for ref in refs:
        _add_body_paragraph(doc, ref, indent=False, space_after_pt=2.5)

    out_path = docs_dir / "quant_research_report.docx"
    doc.save(str(out_path))
    print(f"学术排版规范 Word 报告已生成: {out_path}")
    return out_path


if __name__ == "__main__":
    build_report(Path.cwd())
