import json
import re
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from PIL import Image

PDF_POINTS_TO_MM = 25.4 / 72.0


def audit_figures(figures_dir: Path) -> None:
    pdfs = sorted(figures_dir.glob("fig*.pdf"))
    if len(pdfs) < 6:
        raise RuntimeError(f"预期至少 6 张出版级 PDF 图表，实际仅找到 {len(pdfs)} 张")

    print("=== [1/3] 出版级图表向量与 DPI 合规审计 ===")
    for pdf_path in pdfs:
        raw = pdf_path.read_bytes()
        size_mb = len(raw) / (1024.0 * 1024.0)
        media_match = re.search(
            rb"/MediaBox\s*\[\s*([0-9.\-]+)\s+([0-9.\-]+)\s+([0-9.\-]+)\s+([0-9.\-]+)\s*\]",
            raw,
        )
        if media_match is None:
            raise RuntimeError(f"无法读取 PDF MediaBox: {pdf_path}")

        x0, y0, x1, y1 = (float(media_match.group(i)) for i in range(1, 5))
        width_mm = (x1 - x0) * PDF_POINTS_TO_MM
        height_mm = (y1 - y0) * PDF_POINTS_TO_MM
        has_type3 = b"/Subtype /Type3" in raw
        has_truetype = (b"/Subtype /TrueType" in raw) or (b"/Subtype /Type0" in raw)

        png_path = pdf_path.with_suffix(".png")
        if not png_path.exists():
            raise FileNotFoundError(f"缺少对应 300 DPI PNG 预览图: {png_path}")
        with Image.open(png_path) as img:
            px_w, px_h = img.size
            dpi = img.info.get("dpi", (0, 0))
            dpi_x = float(dpi[0]) if isinstance(dpi, tuple) else float(dpi)

        if has_type3 or not has_truetype or size_mb >= 50.0 or dpi_x < 299.0:
            raise RuntimeError(f"图表 {pdf_path.name} 未通过顶刊规格审计")

        print(
            f"  [PASS] {pdf_path.name:36s} | {width_mm:5.1f} x {height_mm:5.1f} mm | "
            f"{size_mb:.3f} MB | TrueType=True | PNG={px_w}x{px_h}px ({dpi_x:.0f} dpi)"
        )


def audit_word_typography(docx_path: Path) -> None:
    if not docx_path.exists():
        raise FileNotFoundError(f"Word 研究报告不存在: {docx_path}")

    print("=== [2/3] Word 学术报告排版规范审计 ===")
    doc = Document(str(docx_path))
    non_black_runs = 0
    non_tnr_runs = 0
    ea_fonts_used: set[str] = set()

    def _check_paragraphs(paragraphs: list) -> None:
        nonlocal non_black_runs, non_tnr_runs
        for p in paragraphs:
            for r in p.runs:
                if not r.text.strip():
                    continue
                if r.font.color is None or r.font.color.rgb is None or str(r.font.color.rgb) != "000000":
                    non_black_runs += 1
                r_pr = r._element.find(qn("w:rPr"))
                r_fonts = r_pr.find(qn("w:rFonts")) if r_pr is not None else None
                if r_fonts is None or r_fonts.get(qn("w:ascii")) != "Times New Roman":
                    non_tnr_runs += 1
                if r_fonts is not None and r_fonts.get(qn("w:eastAsia")):
                    ea_fonts_used.add(str(r_fonts.get(qn("w:eastAsia"))))

    _check_paragraphs(doc.paragraphs)
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                _check_paragraphs(cell.paragraphs)

    if non_black_runs > 0 or non_tnr_runs > 0:
        raise RuntimeError(
            f"Word 排版规范检查未通过: 非纯黑 run={non_black_runs}, 非 Times New Roman run={non_tnr_runs}"
        )
    if not {"宋体", "黑体"}.issubset(ea_fonts_used):
        raise RuntimeError(f"Word 缺少指定中文字体集合，实际检测到: {ea_fonts_used}")

    print(
        f"  [PASS] {docx_path.name} | 段落数={len(doc.paragraphs)} | 三线表数={len(doc.tables)} | "
        f"全文纯黑=True | 英文 Times New Roman=True | 中文字体={sorted(ea_fonts_used)}"
    )


def audit_summary_integrity(root_dir: Path) -> None:
    print("=== [3/3] 实证数据产物完整性审计 ===")
    tables_dir = root_dir / "results" / "tables"
    required_files = [
        "experiment_summary.json",
        "factor_diagnostics.csv",
        "factor_ic_decay.csv",
        "factor_correlation_matrix.csv",
        "model_comparison.csv",
        "feature_importance.csv",
        "walk_forward_hyperparams.csv",
        "strategy_performance.csv",
        "strategy_net_returns.csv",
        "covariance_diagnostics.csv",
        "overfitting_dsr_audit.csv",
        "tc_sensitivity.csv",
        "ff6_attribution.csv",
        "exposure_audit.csv",
        "vix_regime_performance.csv",
        "calendar_period_performance.csv",
    ]
    for fname in required_files:
        fpath = tables_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            raise FileNotFoundError(f"缺失或为空的实证数据表: {fpath}")

    with (tables_dir / "experiment_summary.json").open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    required_docs = [
        root_dir / "README.md",
        root_dir / "docs" / "research_report.md",
        root_dir / "docs" / "quant_research_report.docx",
        root_dir / "docs" / "mathematical_foundations.md",
        root_dir / "docs" / "application_and_interview_guide.md",
        root_dir / "docs" / "resume_templates.md",
    ]
    for dpath in required_docs:
        if not dpath.exists() or dpath.stat().st_size == 0:
            raise FileNotFoundError(f"缺失或为空的核心交付文档: {dpath}")

    print(
        f"  [PASS] 全部 {len(required_files)} 份实证表格与 {len(required_docs)} 份核心文档齐全 "
        f"(标的={summary['dataset']['n_tickers']}, 样本外天数={summary['dataset']['oos_trading_days']})"
    )


def main() -> None:
    root = Path.cwd()
    audit_figures(root / "results" / "figures")
    audit_word_typography(root / "docs" / "quant_research_report.docx")
    audit_summary_integrity(root)
    print("全部交付物合规审计 100% 通过。")


if __name__ == "__main__":
    main()
