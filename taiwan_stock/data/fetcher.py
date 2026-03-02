"""
台股資料抓取模組
- Yahoo Finance (yfinance): 個股日K、基本面
- TWSE 官方 API: 大盤指數、融資融券
- 自動快取機制: 避免重複下載
"""

import os
import time
import logging
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

CACHE_DIR = Path("taiwan_stock/data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ─── Yahoo Finance 個股資料 ──────────────────────────────────

def fetch_stock_data(
    ticker: str,
    start: str = None,
    end: str = None,
    period: str = "3y",
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    抓取個股 OHLCV 日線資料

    Args:
        ticker: 股票代號，如 '2330.TW'
        start: 開始日期 'YYYY-MM-DD'
        end: 結束日期 'YYYY-MM-DD'
        period: 期間 ('1y', '2y', '3y', '5y')，當 start/end 未指定時使用
        use_cache: 是否使用本機快取

    Returns:
        DataFrame with columns: Open, High, Low, Close, Volume, Adj Close
    """
    cache_file = CACHE_DIR / f"{ticker.replace('.', '_')}.parquet"

    # 嘗試讀快取
    if use_cache and cache_file.exists():
        age_hours = (time.time() - cache_file.stat().st_mtime) / 3600
        if age_hours < 12:
            df = pd.read_parquet(cache_file)
            logger.debug(f"Cache hit: {ticker}")
            return df

    # 從 yfinance 下載
    try:
        if start and end:
            df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        else:
            df = yf.download(ticker, period=period, progress=False, auto_adjust=True)

        if df.empty:
            logger.warning(f"No data for {ticker}")
            return pd.DataFrame()

        # 標準化欄位名稱（yfinance v0.2+ 可能有 MultiIndex）
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        # 快取到磁碟
        df.to_parquet(cache_file)
        logger.info(f"Downloaded {ticker}: {len(df)} rows")
        return df

    except Exception as e:
        logger.error(f"Failed to fetch {ticker}: {e}")
        return pd.DataFrame()


def fetch_multiple_stocks(
    tickers: list,
    period: str = "3y",
    delay: float = 0.3,
) -> dict:
    """
    批次下載多支股票

    Returns:
        dict: {ticker: DataFrame}
    """
    results = {}
    total = len(tickers)
    for i, ticker in enumerate(tickers, 1):
        logger.info(f"[{i}/{total}] Fetching {ticker}...")
        df = fetch_stock_data(ticker, period=period)
        if not df.empty:
            results[ticker] = df
        time.sleep(delay)  # 避免被封鎖
    return results


# ─── TWSE 大盤指數 ────────────────────────────────────────────

def fetch_taiex(period: str = "3y") -> pd.DataFrame:
    """
    抓取台灣加權指數 (^TWII)
    """
    return fetch_stock_data("^TWII", period=period)


# ─── TWSE 融資融券資料 ────────────────────────────────────────

def fetch_margin_data(ticker_no: str, date_str: str = None) -> pd.DataFrame:
    """
    從 TWSE 抓取融資融券資料

    Args:
        ticker_no: 純股票代號 (如 '2330')
        date_str: 'YYYYMMDD' 格式日期，None 則用今天

    Returns:
        DataFrame with margin trading info
    """
    if date_str is None:
        date_str = datetime.now().strftime("%Y%m%d")

    url = (
        f"https://www.twse.com.tw/exchangeReport/MI_MARGN"
        f"?response=json&date={date_str}&selectType=ALL"
    )
    try:
        resp = requests.get(url, timeout=10)
        data = resp.json()
        if data.get("stat") != "OK":
            return pd.DataFrame()
        df = pd.DataFrame(data["data"], columns=data["fields"])
        return df[df["股票代號"] == ticker_no]
    except Exception as e:
        logger.error(f"Margin data error: {e}")
        return pd.DataFrame()


# ─── 上市股票清單 ─────────────────────────────────────────────

def fetch_twse_listed_stocks() -> pd.DataFrame:
    """
    從 TWSE 抓取所有上市股票清單
    """
    cache_file = CACHE_DIR / "twse_listed.parquet"
    if cache_file.exists():
        age_hours = (time.time() - cache_file.stat().st_mtime) / 3600
        if age_hours < 24:
            return pd.read_parquet(cache_file)

    url = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
    try:
        resp = requests.get(url, timeout=15)
        data = resp.json()
        df = pd.DataFrame(data)
        df.to_parquet(cache_file)
        return df
    except Exception as e:
        logger.error(f"TWSE listed stocks error: {e}")
        return pd.DataFrame()


# ─── 基本面資料 ───────────────────────────────────────────────

def fetch_fundamentals(ticker: str) -> dict:
    """
    從 yfinance 抓取基本面資料

    Returns:
        dict with PE, PB, ROE, EPS, revenue_growth, etc.
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            "pe_ratio": info.get("trailingPE"),
            "pb_ratio": info.get("priceToBook"),
            "roe": info.get("returnOnEquity"),
            "roa": info.get("returnOnAssets"),
            "eps": info.get("trailingEps"),
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
            "gross_margin": info.get("grossMargins"),
            "operating_margin": info.get("operatingMargins"),
            "debt_to_equity": info.get("debtToEquity"),
            "current_ratio": info.get("currentRatio"),
            "market_cap": info.get("marketCap"),
            "dividend_yield": info.get("dividendYield"),
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
        }
    except Exception as e:
        logger.error(f"Fundamentals error for {ticker}: {e}")
        return {}


# ─── 工具函式 ─────────────────────────────────────────────────

def clear_cache(ticker: str = None):
    """清除快取（指定股票或全部）"""
    if ticker:
        f = CACHE_DIR / f"{ticker.replace('.', '_')}.parquet"
        if f.exists():
            f.unlink()
    else:
        for f in CACHE_DIR.glob("*.parquet"):
            f.unlink()
        logger.info("All cache cleared.")


def get_recent_trading_days(n: int = 5) -> list:
    """取得最近 N 個交易日（排除假日，近似）"""
    days = []
    d = datetime.now()
    while len(days) < n:
        if d.weekday() < 5:  # 週一至週五
            days.append(d.strftime("%Y-%m-%d"))
        d -= timedelta(days=1)
    return days
