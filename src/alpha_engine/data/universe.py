import pandas as pd

# 覆盖 S&P 500 全部 11 个 GICS 行业的高流动性核心成分股（每行业 8 只，共 88 只）
SECTOR_TICKERS: dict[str, list[str]] = {
    "Information Technology": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "ADBE", "CSCO", "TXN"],
    "Health Care": ["LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "AMGN"],
    "Financials": ["JPM", "BAC", "WFC", "GS", "MS", "BLK", "AXP", "CB"],
    "Consumer Discretionary": ["AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "SBUX", "TJX"],
    "Communication Services": ["GOOGL", "META", "NFLX", "DIS", "CMCSA", "VZ", "T", "TMUS"],
    "Industrials": ["CAT", "HON", "UNP", "GE", "RTX", "DE", "LMT", "UPS"],
    "Consumer Staples": ["WMT", "PG", "COST", "KO", "PEP", "PM", "MDLZ", "CL"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "VLO"],
    "Utilities": ["NEE", "DUK", "SO", "D", "AEP", "SRE", "EXC", "XEL"],
    "Real Estate": ["PLD", "AMT", "EQIX", "SPG", "PSA", "O", "WELL", "DLR"],
    "Materials": ["LIN", "APD", "SHW", "ECL", "FCX", "NEM", "NUE", "VMC"],
}

SECTOR_MAP: dict[str, str] = {
    ticker: sector
    for sector, tickers in SECTOR_TICKERS.items()
    for ticker in tickers
}

UNIVERSE_TICKERS: list[str] = list(SECTOR_MAP.keys())

BENCHMARK_TICKER: str = "SPY"
MACRO_TICKERS: dict[str, str] = {
    "SPY": "spy",
    "^VIX": "vix",
    "^TNX": "tnx",
    "^IRX": "irx",
}


def get_sector_series(tickers: list[str] | pd.Index) -> pd.Series:
    missing = [ticker for ticker in tickers if ticker not in SECTOR_MAP]
    if missing:
        raise KeyError(f"标的缺少 GICS 行业映射: {missing}")
    return pd.Series({ticker: SECTOR_MAP[ticker] for ticker in tickers}, name="sector")
