"""
選股篩選器
- 整合 ML 模型預測機率 + 多層技術過濾條件
- 輸出近期最有上漲機會的股票排行榜
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional, List
from datetime import datetime

from taiwan_stock.config import DEFAULT_STOCK_POOL
from taiwan_stock.data.fetcher import fetch_multiple_stocks, fetch_fundamentals
from taiwan_stock.features.technical import compute_all_features, FEATURE_COLUMNS
from taiwan_stock.models.predictor import StockPredictor, create_labels

logger = logging.getLogger(__name__)


class StockScreener:
    """
    台股選股篩選器

    工作流程:
    1. 抓取所有股票的最新資料
    2. 計算技術指標
    3. 用 ML 模型預測上漲機率
    4. 套用多層技術過濾條件
    5. 輸出排行榜
    """

    def __init__(
        self,
        predictor: StockPredictor = None,
        stock_pool: List[str] = None,
    ):
        self.predictor = predictor
        self.stock_pool = stock_pool or DEFAULT_STOCK_POOL
        self.price_data: Dict[str, pd.DataFrame] = {}
        self.feature_data: Dict[str, pd.DataFrame] = {}
        self.signals: Dict[str, pd.Series] = {}
        self.results: Optional[pd.DataFrame] = None

    def load_data(self, period: str = "3y"):
        """抓取並計算所有股票的特徵"""
        logger.info(f"Loading data for {len(self.stock_pool)} stocks...")
        raw = fetch_multiple_stocks(self.stock_pool, period=period)

        for ticker, df in raw.items():
            feat_df = compute_all_features(df, ticker)
            if not feat_df.empty:
                self.price_data[ticker] = df
                self.feature_data[ticker] = feat_df

        logger.info(f"Loaded {len(self.price_data)} stocks successfully")

    def train_model(self) -> dict:
        """以已載入資料訓練 ML 模型"""
        if not self.feature_data:
            raise RuntimeError("Call load_data() first")

        if self.predictor is None:
            self.predictor = StockPredictor()

        labeled_data = {}
        for ticker, df in self.feature_data.items():
            labeled_data[ticker] = create_labels(df)

        metrics = self.predictor.fit(labeled_data)
        return metrics

    def generate_signals(self) -> Dict[str, pd.Series]:
        """為每支股票生成預測機率時間序列"""
        if self.predictor is None or self.predictor.model is None:
            raise RuntimeError("Model not trained. Call train_model() first.")

        self.signals = {}
        for ticker, df in self.feature_data.items():
            prob = self.predictor.predict_proba(df)
            if not prob.empty:
                self.signals[ticker] = prob

        logger.info(f"Generated signals for {len(self.signals)} stocks")
        return self.signals

    def screen(
        self,
        min_prob: float = 0.60,
        apply_technical_filter: bool = True,
    ) -> pd.DataFrame:
        """
        執行選股篩選

        Args:
            min_prob: ML 模型最低上漲機率門檻
            apply_technical_filter: 是否套用技術過濾條件

        Returns:
            DataFrame 選股結果排行榜
        """
        if not self.signals:
            self.generate_signals()

        rows = []
        for ticker, prob_series in self.signals.items():
            if prob_series.empty:
                continue

            latest_prob = prob_series.iloc[-1]
            df = self.feature_data.get(ticker, pd.DataFrame())
            if df.empty:
                continue

            latest = df.iloc[-1]
            prev = df.iloc[-2] if len(df) > 1 else latest

            # ── ML 機率過濾 ─────────────────────────────
            if latest_prob < min_prob:
                continue

            # ── 技術條件過濾 ──────────────────────────────
            if apply_technical_filter:
                if not _passes_technical_filter(latest):
                    continue

            # ── 計算綜合分數 ──────────────────────────────
            score = _compute_composite_score(latest, latest_prob)

            row = {
                "ticker": ticker,
                "ml_prob": latest_prob,
                "score": score,
                "close": latest.get("Close", np.nan),
                "volume_ratio": latest.get("volume_ratio", np.nan),
                "RSI14": latest.get("RSI14", np.nan),
                "MACD_hist": latest.get("MACD_hist", np.nan),
                "ATR14_pct": latest.get("ATR14_pct", np.nan),
                "BB_position": latest.get("BB_position", np.nan),
                "ADX": latest.get("ADX", np.nan),
                "MA5_above_MA20": latest.get("MA5_above_MA20", 0),
                "MA20_above_MA60": latest.get("MA20_above_MA60", 0),
                "above_MA120": latest.get("above_MA120", 0),
                "KD_golden_cross": latest.get("KD_golden_cross", 0),
                "breakout_20d": latest.get("breakout_20d", 0),
                "ret_5d": latest.get("ret_5d", np.nan),
                "ret_20d": latest.get("ret_20d", np.nan),
                "dist_from_52w_high": latest.get("dist_from_52w_high", np.nan),
                "OBV_above_MA": latest.get("OBV_above_MA", 0),
                "CMF": latest.get("CMF", np.nan),
                "volume_surge": latest.get("volume_surge", 0),
                "date": df.index[-1].date(),
            }
            rows.append(row)

        if not rows:
            logger.warning("No stocks passed the filter!")
            self.results = pd.DataFrame()
            return self.results

        result_df = pd.DataFrame(rows)
        result_df = result_df.sort_values("score", ascending=False).reset_index(drop=True)
        result_df["rank"] = range(1, len(result_df) + 1)

        self.results = result_df
        logger.info(f"Selected {len(result_df)} stocks after filtering")
        return result_df

    def get_top_picks(self, n: int = 10) -> pd.DataFrame:
        """取得前 N 名選股"""
        if self.results is None:
            self.screen()
        return self.results.head(n) if self.results is not None else pd.DataFrame()

    def print_report(self, n: int = 10):
        """印出選股報告"""
        top = self.get_top_picks(n)
        if top.empty:
            print("無符合條件的股票")
            return

        print("\n" + "=" * 70)
        print(f"  台股 AI 選股報告 - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print("=" * 70)
        print(f"  預測上漲天數: 10 個交易日   最低機率門檻: 60%")
        print(f"  共選出 {len(top)} 支股票")
        print("=" * 70)

        cols = ["rank", "ticker", "ml_prob", "score", "close", "RSI14",
                "MACD_hist", "volume_ratio", "ADX", "ret_5d"]
        display = top[cols].copy()
        display["ml_prob"] = display["ml_prob"].map("{:.1%}".format)
        display["score"] = display["score"].map("{:.3f}".format)
        display["RSI14"] = display["RSI14"].map("{:.1f}".format)
        display["ret_5d"] = display["ret_5d"].map("{:.2%}".format)

        print(display.to_string(index=False))
        print("=" * 70)

    def full_pipeline(
        self,
        period: str = "3y",
        min_prob: float = 0.60,
        save_model: bool = True,
    ) -> pd.DataFrame:
        """
        完整流程: 抓資料 → 訓練 → 預測 → 篩選

        Returns:
            選股結果 DataFrame
        """
        self.load_data(period=period)
        metrics = self.train_model()
        self.generate_signals()
        results = self.screen(min_prob=min_prob)

        if save_model and self.predictor:
            self.predictor.save()

        return results


# ─── 技術過濾條件 ─────────────────────────────────────────────

def _passes_technical_filter(row: pd.Series) -> bool:
    """
    多層技術過濾條件（AND 邏輯）
    每個條件都需符合才算通過
    """
    checks = [
        # 趨勢多頭
        row.get("MA5_above_MA20", 0) == 1,          # 5MA > 20MA
        row.get("above_MA20", 0) == 1,               # 價格在 20MA 之上
        # RSI 未超買
        20 < row.get("RSI14", 50) < 75,              # RSI 在合理範圍
        # MACD 正向
        row.get("MACD_hist", 0) > -0.01,             # MACD 柱狀圖非強烈負值
        # 成交量健康
        row.get("volume_ratio", 1) > 0.8,            # 成交量不過於萎縮
        # ADX 有趨勢
        row.get("ADX", 0) > 15,                      # ADX > 15 表示有趨勢
        # 價格未過度超漲
        row.get("dist_from_52w_high", 0) > -0.30,    # 未偏離 52 週高點太遠
    ]
    return all(checks)


def _compute_composite_score(row: pd.Series, ml_prob: float) -> float:
    """
    計算綜合評分 (0~1)
    結合 ML 機率 + 技術指標分數
    """
    tech_scores = []

    # RSI 評分 (40-65 最佳)
    rsi = row.get("RSI14", 50)
    if 40 <= rsi <= 65:
        rsi_score = 1.0
    elif rsi < 40:
        rsi_score = rsi / 40
    else:
        rsi_score = max(0, (100 - rsi) / 35)
    tech_scores.append(("RSI", rsi_score, 0.10))

    # MACD Histogram 評分
    macd_hist = row.get("MACD_hist", 0)
    macd_score = 1.0 if macd_hist > 0 else max(0, 1 + macd_hist * 10)
    tech_scores.append(("MACD", macd_score, 0.15))

    # 趨勢多頭評分
    trend_score = (
        row.get("MA5_above_MA20", 0) * 0.3 +
        row.get("MA20_above_MA60", 0) * 0.3 +
        row.get("above_MA120", 0) * 0.2 +
        row.get("bullish_trend", 0) * 0.2
    )
    tech_scores.append(("Trend", trend_score, 0.20))

    # 成交量評分
    vol_ratio = row.get("volume_ratio", 1)
    vol_score = min(1.0, vol_ratio / 2) if vol_ratio >= 1 else vol_ratio
    tech_scores.append(("Volume", vol_score, 0.10))

    # OBV 評分
    obv_score = row.get("OBV_above_MA", 0)
    tech_scores.append(("OBV", float(obv_score), 0.10))

    # Bollinger Band 位置評分
    bb_pos = row.get("BB_position", 0.5)
    bb_score = 1.0 - abs(bb_pos - 0.4)  # 靠近下軌但不在下軌最佳
    bb_score = max(0.0, min(1.0, bb_score))
    tech_scores.append(("BB", bb_score, 0.10))

    # 突破評分
    breakout = row.get("breakout_20d", 0)
    kd_cross = row.get("KD_golden_cross", 0)
    signal_score = min(1.0, breakout * 0.6 + kd_cross * 0.4)
    tech_scores.append(("Signal", float(signal_score), 0.15))

    # ADX 趨勢強度
    adx = row.get("ADX", 20)
    adx_score = min(1.0, max(0.0, (adx - 15) / 35))
    tech_scores.append(("ADX", adx_score, 0.10))

    # 加權技術分
    tech_total_weight = sum(w for _, _, w in tech_scores)
    tech_score = sum(s * w for _, s, w in tech_scores) / tech_total_weight

    # ML + 技術 綜合分數 (ML 佔 50%, 技術 佔 50%)
    composite = ml_prob * 0.5 + tech_score * 0.5
    return composite
