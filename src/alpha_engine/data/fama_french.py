import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

FF5_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
)
MOM_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Momentum_Factor_daily_CSV.zip"
)


def _download_french_csv(url: str) -> pd.DataFrame:
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise RuntimeError(f"Kenneth French 压缩包内未找到 CSV 文件: {url}")
        raw_text = archive.read(csv_members[0]).decode("latin-1")

    lines = raw_text.splitlines()
    header_idx: int | None = None
    data_lines: list[str] = []

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        first_token = stripped.split(",")[0].strip()
        if first_token.isdigit() and len(first_token) == 8:
            if header_idx is None:
                header_idx = idx - 1
            data_lines.append(stripped)
        elif header_idx is not None and data_lines:
            # 遇到日频表尾部注释区时停止解析
            break

    if header_idx is None or not data_lines:
        raise RuntimeError(f"无法定位 Kenneth French 日频数据起始行: {url}")

    header_line = lines[header_idx].strip()
    csv_payload = "\n".join([header_line, *data_lines])
    df = pd.read_csv(io.StringIO(csv_payload))
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col].astype(str).str.strip(), format="%Y%m%d")
    df = df.set_index(date_col)
    df.columns = [col.strip() for col in df.columns]
    df = df.apply(pd.to_numeric, errors="coerce") / 100.0
    return df.sort_index()


def load_fama_french_factors(
    cache_dir: Path,
    force_refresh: bool = False,
) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "fama_french_5_mom_daily.parquet"

    if cache_path.exists() and not force_refresh:
        return pd.read_parquet(cache_path)

    ff5 = _download_french_csv(FF5_DAILY_URL)
    mom = _download_french_csv(MOM_DAILY_URL)
    mom_col = mom.columns[0]
    mom = mom.rename(columns={mom_col: "UMD"})

    combined = ff5.join(mom[["UMD"]], how="inner")
    expected_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD", "RF"]
    missing = [col for col in expected_cols if col not in combined.columns]
    if missing:
        raise KeyError(f"Kenneth French 因子表缺少必要列: {missing}")

    combined = combined[expected_cols].dropna()
    combined.to_parquet(cache_path)
    return combined
