"""
技術指標特徵工程模組
涵蓋 60+ 個技術指標，分類如下：
1. 趨勢類: MA, EMA, MACD, ADX, Ichimoku
2. 震盪類: RSI, KD, CCI, Williams %R, MFI
3. 波動類: Bollinger Bands, ATR, Keltner Channel
4. 成交量類: OBV, VWAP, Volume Ratio, CMF
5. 形態類: 蠟燭形態、支撐/壓力突破
6. 統計類: 報酬率、Z-score、Beta
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


def compute_all_features(df: pd.DataFrame, ticker: str = "") -> pd.DataFrame:
    """
    一次計算所有技術指標特徵

    Args:
        df: OHLCV DataFrame，index 為 DatetimeIndex
        ticker: 股票代號 (僅用於 logging)

    Returns:
        df with 60+ additional feature columns
    """
    if df.empty or len(df) < 60:
        logger.warning(f"{ticker}: Insufficient data ({len(df)} rows)")
        return df

    df = df.copy()

    # 確保欄位存在
    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in df.columns:
            logger.error(f"{ticker}: Missing column {col}")
            return df

    o = df["Open"]
    h = df["High"]
    l = df["Low"]
    c = df["Close"]
    v = df["Volume"]

    # ─── 1. 趨勢指標 ─────────────────────────────────────────

    # 移動平均
    for n in [5, 10, 20, 60, 120]:
        df[f"MA{n}"] = c.rolling(n).mean()
        df[f"EMA{n}"] = c.ewm(span=n, adjust=False).mean()

    # MA 斜率 (趨勢強度)
    df["MA5_slope"] = df["MA5"].pct_change(3)
    df["MA20_slope"] = df["MA20"].pct_change(5)

    # 黃金/死亡交叉信號
    df["MA5_above_MA20"] = (df["MA5"] > df["MA20"]).astype(int)
    df["MA20_above_MA60"] = (df["MA20"] > df["MA60"]).astype(int)
    df["EMA12_above_EMA26"] = (df["EMA12"] > df["EMA26"]).astype(int)

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]
    df["MACD_hist_positive"] = (df["MACD_hist"] > 0).astype(int)
    df["MACD_hist_growing"] = (df["MACD_hist"] > df["MACD_hist"].shift(1)).astype(int)

    # ADX (Average Directional Index)
    df = _compute_adx(df, h, l, c, period=14)

    # Parabolic SAR (簡化版)
    df["above_MA20"] = (c > df["MA20"]).astype(int)
    df["above_MA60"] = (c > df["MA60"]).astype(int)
    df["above_MA120"] = (c > df["MA120"]).astype(int)

    # 距離均線的比例
    df["dist_MA20"] = (c - df["MA20"]) / df["MA20"]
    df["dist_MA60"] = (c - df["MA60"]) / df["MA60"]
    df["dist_EMA20"] = (c - df["EMA20"]) / df["EMA20"]

    # ─── 2. 震盪指標 ─────────────────────────────────────────

    # RSI
    for n in [6, 14, 28]:
        df[f"RSI{n}"] = _compute_rsi(c, n)

    # RSI 訊號
    df["RSI14_oversold"] = (df["RSI14"] < 30).astype(int)
    df["RSI14_overbought"] = (df["RSI14"] > 70).astype(int)
    df["RSI14_rising"] = (df["RSI14"] > df["RSI14"].shift(3)).astype(int)

    # KD 隨機震盪
    df["K"], df["D"] = _compute_kd(h, l, c)
    df["K_above_D"] = (df["K"] > df["D"]).astype(int)
    df["KD_golden_cross"] = (
        (df["K"] > df["D"]) & (df["K"].shift(1) <= df["D"].shift(1))
    ).astype(int)
    df["K_oversold"] = (df["K"] < 20).astype(int)

    # CCI
    df["CCI"] = _compute_cci(h, l, c, period=20)
    df["CCI_oversold"] = (df["CCI"] < -100).astype(int)

    # Williams %R
    df["WilliamsR"] = _compute_williams_r(h, l, c, period=14)

    # MFI (Money Flow Index)
    df["MFI"] = _compute_mfi(h, l, c, v, period=14)
    df["MFI_oversold"] = (df["MFI"] < 20).astype(int)

    # ─── 3. 波動指標 ─────────────────────────────────────────

    # ATR
    df["ATR14"] = _compute_atr(h, l, c, period=14)
    df["ATR14_pct"] = df["ATR14"] / c  # 相對波動度
    df["ATR_expanding"] = (df["ATR14"] > df["ATR14"].rolling(10).mean()).astype(int)

    # Bollinger Bands
    df["BB_mid"] = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    df["BB_upper"] = df["BB_mid"] + 2 * bb_std
    df["BB_lower"] = df["BB_mid"] - 2 * bb_std
    df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / df["BB_mid"]
    df["BB_position"] = (c - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"] + 1e-8)
    df["BB_squeeze"] = (df["BB_width"] < df["BB_width"].rolling(20).mean()).astype(int)
    df["price_above_BB_upper"] = (c > df["BB_upper"]).astype(int)
    df["price_below_BB_lower"] = (c < df["BB_lower"]).astype(int)

    # Keltner Channel
    df["KC_mid"] = df["EMA20"]
    df["KC_upper"] = df["KC_mid"] + 2 * df["ATR14"]
    df["KC_lower"] = df["KC_mid"] - 2 * df["ATR14"]
    df["KC_position"] = (c - df["KC_lower"]) / (df["KC_upper"] - df["KC_lower"] + 1e-8)

    # ─── 4. 成交量指標 ───────────────────────────────────────

    # OBV
    df["OBV"] = _compute_obv(c, v)
    df["OBV_MA20"] = df["OBV"].rolling(20).mean()
    df["OBV_above_MA"] = (df["OBV"] > df["OBV_MA20"]).astype(int)
    df["OBV_trend"] = df["OBV"].diff(10)

    # VWAP (每日滾動)
    typical_price = (h + l + c) / 3
    df["VWAP"] = (typical_price * v).rolling(20).sum() / v.rolling(20).sum()
    df["price_above_VWAP"] = (c > df["VWAP"]).astype(int)

    # 成交量比率
    df["volume_MA5"] = v.rolling(5).mean()
    df["volume_MA20"] = v.rolling(20).mean()
    df["volume_ratio"] = v / (df["volume_MA20"] + 1)  # 量比
    df["volume_surge"] = (df["volume_ratio"] > 2).astype(int)  # 量增 2 倍
    df["volume_shrink"] = (df["volume_ratio"] < 0.5).astype(int)  # 縮量

    # CMF (Chaikin Money Flow)
    df["CMF"] = _compute_cmf(h, l, c, v, period=20)
    df["CMF_positive"] = (df["CMF"] > 0).astype(int)

    # ─── 5. 報酬率特徵 ───────────────────────────────────────

    for n in [1, 3, 5, 10, 20, 60]:
        df[f"ret_{n}d"] = c.pct_change(n)

    # 近期高點/低點距離
    df["dist_from_52w_high"] = (c - h.rolling(252).max()) / (h.rolling(252).max() + 1e-8)
    df["dist_from_52w_low"] = (c - l.rolling(252).min()) / (l.rolling(252).min() + 1e-8)
    df["dist_from_20d_high"] = (c - h.rolling(20).max()) / (h.rolling(20).max() + 1e-8)
    df["dist_from_20d_low"] = (c - l.rolling(20).min()) / (l.rolling(20).min() + 1e-8)

    # 連漲/連跌天數
    df["consecutive_up"] = _consecutive_direction(c, up=True)
    df["consecutive_down"] = _consecutive_direction(c, up=False)

    # ─── 6. 統計特徵 ─────────────────────────────────────────

    # 波動度
    df["volatility_10d"] = c.pct_change().rolling(10).std() * np.sqrt(252)
    df["volatility_20d"] = c.pct_change().rolling(20).std() * np.sqrt(252)

    # 動能 Z-score
    ret_20 = c.pct_change(20)
    df["momentum_zscore"] = (ret_20 - ret_20.rolling(60).mean()) / (ret_20.rolling(60).std() + 1e-8)

    # 高低點收盤位置 (今日蠟燭強弱)
    df["candle_position"] = (c - l) / (h - l + 1e-8)
    df["candle_body"] = abs(c - o) / (h - l + 1e-8)

    # 跳空缺口
    df["gap_up"] = ((o > h.shift(1)) & (o > c.shift(1))).astype(int)
    df["gap_down"] = ((o < l.shift(1)) & (o < c.shift(1))).astype(int)

    # 突破前高
    df["breakout_20d"] = (
        (c > h.shift(1).rolling(20).max()) & (df["volume_ratio"] > 1.5)
    ).astype(int)

    logger.debug(f"{ticker}: computed {len([col for col in df.columns if col not in ['Open','High','Low','Close','Volume']])} features")
    return df


# ─── 子計算函式 ──────────────────────────────────────────────

def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).ewm(com=period - 1, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(com=period - 1, adjust=False).mean()
    rs = gain / (loss + 1e-8)
    return 100 - (100 / (1 + rs))


def _compute_kd(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 9
):
    lowest_low = low.rolling(period).min()
    highest_high = high.rolling(period).max()
    rsv = (close - lowest_low) / (highest_high - lowest_low + 1e-8) * 100
    K = rsv.ewm(com=2, adjust=False).mean()
    D = K.ewm(com=2, adjust=False).mean()
    return K, D


def _compute_cci(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20
) -> pd.Series:
    tp = (high + low + close) / 3
    ma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (tp - ma) / (0.015 * mad + 1e-8)


def _compute_williams_r(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    return -100 * (hh - close) / (hh - ll + 1e-8)


def _compute_mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 14,
) -> pd.Series:
    tp = (high + low + close) / 3
    mf = tp * volume
    pos_mf = mf.where(tp > tp.shift(1), 0.0).rolling(period).sum()
    neg_mf = mf.where(tp < tp.shift(1), 0.0).rolling(period).sum()
    mfr = pos_mf / (neg_mf + 1e-8)
    return 100 - 100 / (1 + mfr)


def _compute_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def _compute_adx(
    df: pd.DataFrame,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.DataFrame:
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=period, adjust=False).mean()

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    pos_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    neg_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    pdi = 100 * pos_dm.ewm(span=period, adjust=False).mean() / (atr + 1e-8)
    ndi = 100 * neg_dm.ewm(span=period, adjust=False).mean() / (atr + 1e-8)
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi + 1e-8)
    df["ADX"] = dx.ewm(span=period, adjust=False).mean()
    df["PDI"] = pdi
    df["NDI"] = ndi
    df["ADX_strong"] = (df["ADX"] > 25).astype(int)
    df["bullish_trend"] = ((pdi > ndi) & (df["ADX"] > 20)).astype(int)
    return df


def _compute_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()


def _compute_cmf(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 20,
) -> pd.Series:
    clv = ((close - low) - (high - close)) / (high - low + 1e-8)
    mf = clv * volume
    return mf.rolling(period).sum() / (volume.rolling(period).sum() + 1e-8)


def _consecutive_direction(close: pd.Series, up: bool = True) -> pd.Series:
    """計算連續上漲/下跌天數"""
    direction = close.diff() > 0 if up else close.diff() < 0
    result = pd.Series(0, index=close.index, dtype=int)
    count = 0
    for i, val in enumerate(direction):
        if val:
            count += 1
        else:
            count = 0
        result.iloc[i] = count
    return result


# ─── 特徵篩選 ────────────────────────────────────────────────

FEATURE_COLUMNS = [
    # 趨勢
    "MA5_slope", "MA20_slope", "MA5_above_MA20", "MA20_above_MA60",
    "EMA12_above_EMA26", "MACD", "MACD_signal", "MACD_hist",
    "MACD_hist_positive", "MACD_hist_growing",
    "ADX", "ADX_strong", "bullish_trend", "PDI", "NDI",
    "dist_MA20", "dist_MA60", "dist_EMA20",
    "above_MA20", "above_MA60", "above_MA120",
    # 震盪
    "RSI6", "RSI14", "RSI28",
    "RSI14_oversold", "RSI14_overbought", "RSI14_rising",
    "K", "D", "K_above_D", "KD_golden_cross", "K_oversold",
    "CCI", "CCI_oversold", "WilliamsR", "MFI", "MFI_oversold",
    # 波動
    "ATR14_pct", "ATR_expanding",
    "BB_width", "BB_position", "BB_squeeze",
    "price_above_BB_upper", "price_below_BB_lower",
    "KC_position",
    # 成交量
    "volume_ratio", "volume_surge", "volume_shrink",
    "OBV_above_MA", "OBV_trend",
    "price_above_VWAP", "CMF", "CMF_positive",
    # 報酬
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d",
    "dist_from_52w_high", "dist_from_52w_low",
    "dist_from_20d_high", "dist_from_20d_low",
    "consecutive_up", "consecutive_down",
    # 統計
    "volatility_10d", "volatility_20d", "momentum_zscore",
    "candle_position", "candle_body",
    "gap_up", "gap_down", "breakout_20d",
]
