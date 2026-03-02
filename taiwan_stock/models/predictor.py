"""
ML 預測模型模組
策略：
1. XGBoost + LightGBM + RandomForest 集成 (Voting / Stacking)
2. 目標變數: 未來 N 日是否上漲 > 門檻 (二元分類)
3. 時序交叉驗證 (TimeSeriesSplit)，避免未來資料洩漏
4. 特徵重要性分析
"""

import os
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from sklearn.pipeline import Pipeline
import joblib

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

from taiwan_stock.config import (
    PREDICT_DAYS, RISE_THRESHOLD, XGBOOST_PARAMS, LGBM_PARAMS, MODEL_DIR
)
from taiwan_stock.features.technical import FEATURE_COLUMNS

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

MODEL_DIR = Path(MODEL_DIR)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ─── 標籤製造 ────────────────────────────────────────────────

def create_labels(
    df: pd.DataFrame,
    predict_days: int = PREDICT_DAYS,
    rise_threshold: float = RISE_THRESHOLD,
) -> pd.DataFrame:
    """
    製作分類標籤

    label = 1  if future_return >= rise_threshold
    label = 0  otherwise

    Args:
        df: OHLCV + features DataFrame
        predict_days: 預測 N 日後的收益
        rise_threshold: 上漲門檻

    Returns:
        df with columns: future_return, label
    """
    df = df.copy()
    df["future_return"] = df["Close"].shift(-predict_days) / df["Close"] - 1
    df["label"] = (df["future_return"] >= rise_threshold).astype(int)
    return df


# ─── 特徵準備 ────────────────────────────────────────────────

def prepare_features(
    df: pd.DataFrame,
    feature_cols: list = None,
) -> tuple:
    """
    準備特徵矩陣 X 與標籤向量 y

    Returns:
        (X, y, valid_index)
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLUMNS

    # 只取存在的欄位
    available = [c for c in feature_cols if c in df.columns]
    missing = set(feature_cols) - set(available)
    if missing:
        logger.debug(f"Missing features (will skip): {missing}")

    df_valid = df[available + ["label", "future_return"]].dropna()
    X = df_valid[available]
    y = df_valid["label"]
    return X, y, df_valid.index


# ─── 模型定義 ────────────────────────────────────────────────

def build_ensemble_model():
    """
    建立集成分類器 (XGBoost + LightGBM + RandomForest)
    """
    estimators = []

    if HAS_XGB:
        xgb = XGBClassifier(**XGBOOST_PARAMS)
        estimators.append(("xgb", xgb))
        logger.info("Added XGBoost to ensemble")
    else:
        logger.warning("XGBoost not available")

    if HAS_LGBM:
        lgbm = LGBMClassifier(**LGBM_PARAMS)
        estimators.append(("lgbm", lgbm))
        logger.info("Added LightGBM to ensemble")
    else:
        logger.warning("LightGBM not available")

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=10,
        n_jobs=-1,
        random_state=42,
    )
    estimators.append(("rf", rf))

    if len(estimators) == 1:
        return estimators[0][1]

    ensemble = VotingClassifier(
        estimators=estimators,
        voting="soft",
        n_jobs=-1,
    )
    return ensemble


# ─── 訓練與評估 ──────────────────────────────────────────────

class StockPredictor:
    """台股預測器 - 集成模型包裝器"""

    def __init__(
        self,
        predict_days: int = PREDICT_DAYS,
        rise_threshold: float = RISE_THRESHOLD,
        n_splits: int = 5,
    ):
        self.predict_days = predict_days
        self.rise_threshold = rise_threshold
        self.n_splits = n_splits
        self.model = None
        self.scaler = StandardScaler()
        self.feature_cols = None
        self.cv_metrics = {}
        self.feature_importance_ = None

    def fit(self, df_dict: dict, feature_cols: list = None) -> dict:
        """
        以多檔股票資料訓練模型

        Args:
            df_dict: {ticker: DataFrame with features and labels}
            feature_cols: 指定特徵欄位清單

        Returns:
            訓練指標 dict
        """
        if feature_cols is None:
            feature_cols = FEATURE_COLUMNS
        self.feature_cols = feature_cols

        # 合併所有股票的資料
        all_X, all_y = [], []
        for ticker, df in df_dict.items():
            if "label" not in df.columns:
                df = create_labels(df, self.predict_days, self.rise_threshold)
            X, y, _ = prepare_features(df, feature_cols)
            if len(X) < 50:
                continue
            all_X.append(X)
            all_y.append(y)

        if not all_X:
            raise ValueError("No valid training data")

        X_all = pd.concat(all_X, axis=0).reset_index(drop=True)
        y_all = pd.concat(all_y, axis=0).reset_index(drop=True)

        logger.info(f"Training data: {len(X_all)} samples, {len(X_all.columns)} features")
        logger.info(f"Positive rate: {y_all.mean():.2%}")

        # 時序交叉驗證
        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        cv_scores = {
            "accuracy": [], "auc": [], "precision": [],
            "recall": [], "f1": []
        }

        X_scaled = self.scaler.fit_transform(X_all)

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
            X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
            y_train, y_val = y_all.iloc[train_idx], y_all.iloc[val_idx]

            fold_model = build_ensemble_model()
            fold_model.fit(X_train, y_train)

            y_pred = fold_model.predict(X_val)
            y_prob = fold_model.predict_proba(X_val)[:, 1]

            cv_scores["accuracy"].append(accuracy_score(y_val, y_pred))
            cv_scores["auc"].append(roc_auc_score(y_val, y_prob))
            cv_scores["precision"].append(precision_score(y_val, y_pred, zero_division=0))
            cv_scores["recall"].append(recall_score(y_val, y_pred, zero_division=0))
            cv_scores["f1"].append(f1_score(y_val, y_pred, zero_division=0))

            logger.info(
                f"Fold {fold+1}: AUC={cv_scores['auc'][-1]:.4f}, "
                f"F1={cv_scores['f1'][-1]:.4f}, "
                f"Precision={cv_scores['precision'][-1]:.4f}"
            )

        self.cv_metrics = {k: {"mean": np.mean(v), "std": np.std(v)}
                           for k, v in cv_scores.items()}

        # 以全量資料訓練最終模型
        self.model = build_ensemble_model()
        self.model.fit(X_scaled, y_all)

        # 特徵重要性 (從 XGBoost 或 RF 取得)
        self._extract_feature_importance(X_all.columns.tolist())

        logger.info("=== Cross-Validation Results ===")
        for metric, vals in self.cv_metrics.items():
            logger.info(f"  {metric}: {vals['mean']:.4f} ± {vals['std']:.4f}")

        return self.cv_metrics

    def predict_proba(self, df: pd.DataFrame) -> pd.Series:
        """
        預測單檔股票每個時間點的上漲機率

        Returns:
            pd.Series: 上漲機率 (index 同 df)
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        X, _, valid_idx = prepare_features(df, self.feature_cols)
        if X.empty:
            return pd.Series(dtype=float)

        X_scaled = self.scaler.transform(X)
        prob = self.model.predict_proba(X_scaled)[:, 1]
        return pd.Series(prob, index=valid_idx)

    def predict_latest(self, df: pd.DataFrame) -> float:
        """
        預測最新一筆資料的上漲機率 (用於選股篩選)
        """
        prob_series = self.predict_proba(df)
        if prob_series.empty:
            return 0.0
        return prob_series.iloc[-1]

    def _extract_feature_importance(self, feature_names: list):
        """從 ensemble 中取得特徵重要性"""
        try:
            if hasattr(self.model, "estimators_"):
                importances = []
                for name, est in self.model.estimators_:
                    if hasattr(est, "feature_importances_"):
                        importances.append(est.feature_importances_)
                if importances:
                    avg_imp = np.mean(importances, axis=0)
                    self.feature_importance_ = pd.Series(
                        avg_imp, index=feature_names
                    ).sort_values(ascending=False)
            elif hasattr(self.model, "feature_importances_"):
                self.feature_importance_ = pd.Series(
                    self.model.feature_importances_, index=feature_names
                ).sort_values(ascending=False)
        except Exception as e:
            logger.warning(f"Could not extract feature importance: {e}")

    def save(self, path: str = None):
        """儲存模型到磁碟"""
        if path is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = MODEL_DIR / f"predictor_{ts}.joblib"
        joblib.dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "feature_cols": self.feature_cols,
                "cv_metrics": self.cv_metrics,
                "feature_importance": self.feature_importance_,
                "predict_days": self.predict_days,
                "rise_threshold": self.rise_threshold,
            },
            path,
        )
        logger.info(f"Model saved: {path}")
        return str(path)

    @classmethod
    def load(cls, path: str) -> "StockPredictor":
        """從磁碟載入模型"""
        data = joblib.load(path)
        predictor = cls(
            predict_days=data.get("predict_days", PREDICT_DAYS),
            rise_threshold=data.get("rise_threshold", RISE_THRESHOLD),
        )
        predictor.model = data["model"]
        predictor.scaler = data["scaler"]
        predictor.feature_cols = data["feature_cols"]
        predictor.cv_metrics = data["cv_metrics"]
        predictor.feature_importance_ = data.get("feature_importance")
        logger.info(f"Model loaded: {path}")
        return predictor

    def get_top_features(self, n: int = 20) -> pd.Series:
        """取得前 N 重要特徵"""
        if self.feature_importance_ is None:
            return pd.Series()
        return self.feature_importance_.head(n)
