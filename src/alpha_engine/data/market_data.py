from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from alpha_engine.data.universe import MACRO_TICKERS, UNIVERSE_TICKERS, get_sector_series


@dataclass(frozen=True)
class MarketDataset:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    dollar_volume: pd.DataFrame
    returns: pd.DataFrame
    macro: pd.DataFrame
    sectors: pd.Series

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index


def _extract_field_panel(raw: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    if isinstance(raw.columns, pd.MultiIndex):
        if field not in raw.columns.get_level_values(0):
            raise KeyError(f"行情数据缺少字段 {field}")
        panel = raw[field].copy()
    else:
        if field not in raw.columns:
            raise KeyError(f"单标的行情数据缺少字段 {field}")
        panel = raw[[field]].copy()
        panel.columns = tickers[:1]

    panel.index = pd.to_datetime(panel.index).tz_localize(None)
    panel = panel.sort_index()
    available = [t for t in tickers if t in panel.columns]
    return panel[available].astype(float)


def _download_equity_panels(
    tickers: list[str],
    start_date: str,
    end_date: str,
) -> dict[str, pd.DataFrame]:
    raw = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="column",
    )
    if raw.empty:
        raise RuntimeError("Yahoo Finance 未返回任何股票行情数据")

    fields = ["Open", "High", "Low", "Close", "Volume"]
    return {field.lower(): _extract_field_panel(raw, field, tickers) for field in fields}


def _download_macro_panel(start_date: str, end_date: str) -> pd.DataFrame:
    symbols = list(MACRO_TICKERS.keys())
    raw = yf.download(
        tickers=symbols,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="column",
    )
    if raw.empty:
        raise RuntimeError("Yahoo Finance 未返回任何基准与宏观代理数据")

    close = _extract_field_panel(raw, "Close", symbols)
    renamed = close.rename(columns=MACRO_TICKERS)
    if "spy" not in renamed.columns:
        raise RuntimeError("未能获取 SPY 市场基准收盘价")

    # 仅按 SPY 真实交易日历匹配，宏观序列严格向前填充最多 5 日（禁止向后填充）
    trading_index = renamed["spy"].dropna().index
    macro = renamed.reindex(trading_index).ffill(limit=5)
    macro["spy_ret"] = macro["spy"].pct_change()
    macro["vix_chg_5d"] = macro["vix"].pct_change(5)
    macro["term_spread"] = macro["tnx"] - macro["irx"]
    return macro


def load_market_dataset(
    start_date: str,
    end_date: str,
    cache_dir: Path,
    tickers: list[str] | None = None,
    min_history_days: int = 750,
    max_missing_ratio: float = 0.05,
    force_refresh: bool = False,
) -> MarketDataset:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_tickers = list(UNIVERSE_TICKERS if tickers is None else tickers)

    cache_tag = f"{start_date}_{end_date}_{len(target_tickers)}"
    field_names = ["open", "high", "low", "close", "volume"]
    field_paths = {name: cache_dir / f"equity_{name}_{cache_tag}.parquet" for name in field_names}
    macro_path = cache_dir / f"macro_{cache_tag}.parquet"

    cache_ready = (
        not force_refresh
        and macro_path.exists()
        and all(path.exists() for path in field_paths.values())
    )

    if cache_ready:
        panels = {name: pd.read_parquet(path) for name, path in field_paths.items()}
        macro = pd.read_parquet(macro_path)
    else:
        macro = _download_macro_panel(start_date=start_date, end_date=end_date)
        raw_panels = _download_equity_panels(
            tickers=target_tickers,
            start_date=start_date,
            end_date=end_date,
        )

        # 匹配至 SPY 交易日历并筛除缺失率过高或历史长度不足的标的
        calendar = macro.index
        aligned_close = raw_panels["close"].reindex(calendar)
        valid_counts = aligned_close.notna().sum(axis=0)
        missing_ratios = 1.0 - (valid_counts / len(calendar))
        valid_tickers = [
            ticker
            for ticker in target_tickers
            if ticker in aligned_close.columns
            and valid_counts[ticker] >= min_history_days
            and missing_ratios[ticker] <= max_missing_ratio
        ]

        if len(valid_tickers) < 30:
            raise RuntimeError(
                f"清洗后有效股票数量过少 ({len(valid_tickers)})，请检查网络或标的池配置"
            )

        panels = {}
        for name in field_names:
            aligned = raw_panels[name].reindex(calendar)[valid_tickers]
            # 仅允许最多 2 个交易日的前向填充以处理偶发缺失，严禁使用 bfill 避免前视偏差
            panels[name] = aligned.ffill(limit=2)
            panels[name].to_parquet(field_paths[name])

        macro.to_parquet(macro_path)

    close = panels["close"]
    volume = panels["volume"].clip(lower=0.0)
    dollar_volume = (close * volume).replace(0.0, np.nan)
    returns = close.pct_change(fill_method=None)

    # 清洗极端数据异常值（保护模型不被错误复权点破坏，同时保留真实大幅波动）
    returns = returns.where((returns > -0.80) & (returns < 3.0))
    sectors = get_sector_series(close.columns)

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
