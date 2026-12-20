from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from alpha_engine.data.market_data import MarketDataset, _extract_field_panel

CSI300_SECTOR_TICKERS: dict[str, list[str]] = {
    "Financials": [
        "601318.SS", "600036.SS", "601166.SS", "600030.SS",
        "601398.SS", "601601.SS", "000001.SZ",
    ],
    "Consumer Staples": [
        "600519.SS", "000858.SZ", "600887.SS", "000568.SZ",
        "603288.SS", "002304.SZ", "600809.SS",
    ],
    "Consumer Discretionary": [
        "000333.SZ", "000651.SZ", "600690.SS", "002594.SZ",
        "601888.SS", "600104.SS", "601633.SS",
    ],
    "Health Care": [
        "600276.SS", "300015.SZ", "000538.SZ", "600436.SS",
        "000661.SZ", "600196.SS", "002007.SZ",
    ],
    "Technology": [
        "002415.SZ", "002475.SZ", "000725.SZ", "002230.SZ",
        "600588.SS", "000063.SZ", "600050.SS",
    ],
    "Industrials": [
        "600031.SS", "601766.SS", "601668.SS", "600009.SS",
        "601111.SS", "601006.SS", "600406.SS",
    ],
    "Energy & Materials": [
        "601088.SS", "601857.SS", "600028.SS", "601899.SS",
        "600309.SS", "600585.SS", "600019.SS",
    ],
    "Utilities & Transport": [
        "600900.SS", "600011.SS", "601919.SS", "600018.SS",
        "600795.SS", "600886.SS", "601985.SS",
    ],
}

CSI300_SECTOR_MAP: dict[str, str] = {
    ticker: sector
    for sector, tickers in CSI300_SECTOR_TICKERS.items()
    for ticker in tickers
}

CSI300_TICKERS: list[str] = list(CSI300_SECTOR_MAP.keys())
CSI300_BENCHMARK: str = "510300.SS"


def load_china_a_share_dataset(
    start_date: str = "2016-01-01",
    end_date: str = "2026-12-18",
    cache_dir: Path = Path("data/cache"),
    min_history_days: int = 1200,
    max_missing_ratio: float = 0.08,
    force_refresh: bool = False,
) -> MarketDataset:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"cn_csi300_{start_date}_{end_date}_{len(CSI300_TICKERS)}"
    field_names = ["open", "high", "low", "close", "volume"]
    field_paths = {name: cache_dir / f"{tag}_{name}.parquet" for name in field_names}
    macro_path = cache_dir / f"{tag}_macro.parquet"

    cache_ready = (
        not force_refresh
        and macro_path.exists()
        and all(path.exists() for path in field_paths.values())
    )

    if cache_ready:
        panels = {name: pd.read_parquet(path) for name, path in field_paths.items()}
        macro = pd.read_parquet(macro_path)
    else:
        raw_bench = yf.download(
            tickers=[CSI300_BENCHMARK],
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
            group_by="column",
        )
        bench_close = _extract_field_panel(raw_bench, "Close", [CSI300_BENCHMARK])[CSI300_BENCHMARK].dropna()
        calendar = bench_close.index

        # 构造与美股 MarketDataset 统一接口的基准与市场已实现波动状态列
        bench_ret = bench_close.pct_change()
        realized_vol_21 = bench_ret.rolling(21, min_periods=15).std() * np.sqrt(252.0) * 100.0
        macro = pd.DataFrame(
            {
                "spy": bench_close,
                "spy_ret": bench_ret,
                "vix": realized_vol_21,
                "vix_chg_5d": realized_vol_21.pct_change(5),
                "term_spread": bench_close.pct_change(63) - bench_close.pct_change(21),
            },
            index=calendar,
        ).ffill(limit=5)

        raw_eq = yf.download(
            tickers=CSI300_TICKERS,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
            threads=True,
            group_by="column",
        )
        if raw_eq.empty:
            raise RuntimeError("未能从 Yahoo Finance 获取中国 A 股行情数据")

        raw_panels = {
            field.lower(): _extract_field_panel(raw_eq, field, CSI300_TICKERS)
            for field in ["Open", "High", "Low", "Close", "Volume"]
        }
        aligned_close = raw_panels["close"].reindex(calendar)
        valid_counts = aligned_close.notna().sum(axis=0)
        missing_ratios = 1.0 - (valid_counts / len(calendar))
        valid_tickers = [
            t
            for t in CSI300_TICKERS
            if t in aligned_close.columns
            and valid_counts[t] >= min_history_days
            and missing_ratios[t] <= max_missing_ratio
        ]
        if len(valid_tickers) < 30:
            raise RuntimeError(f"清洗后有效中国 A 股标的不足: {len(valid_tickers)}")

        panels = {}
        for name in field_names:
            aligned = raw_panels[name].reindex(calendar)[valid_tickers].ffill(limit=3)
            panels[name] = aligned
            aligned.to_parquet(field_paths[name])
        macro.to_parquet(macro_path)

    close = panels["close"]
    volume = panels["volume"].clip(lower=0.0)
    dollar_volume = (close * volume).replace(0.0, np.nan)
    returns = close.pct_change(fill_method=None)
    returns = returns.where((returns > -0.35) & (returns < 0.35))
    sectors = pd.Series({t: CSI300_SECTOR_MAP[t] for t in close.columns}, name="sector")

    return MarketDataset(
        open=panels["open"],
        high=panels["high"],
        low=panels["low"],
        close=close,
        volume=volume,
        dollar_volume=dollar_volume,
        returns=returns,
        macro=macro,
        sectors=sectors,
    )
