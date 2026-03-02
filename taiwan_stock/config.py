"""
台股預測系統 - 核心設定檔
"""

# ─── 預測設定 ────────────────────────────────────────────────
PREDICT_DAYS = 10          # 預測未來 N 個交易日
RISE_THRESHOLD = 0.03      # 上漲門檻 (3%) → 正樣本
LOOKBACK_DAYS = 60         # 特徵計算回看天數

# ─── 資料設定 ────────────────────────────────────────────────
DATA_DIR = "taiwan_stock/data/cache"
MODEL_DIR = "taiwan_stock/models/saved"
REPORT_DIR = "taiwan_stock/reports"

# ─── 台股主要股票池 (上市 + 上櫃 龍頭股) ─────────────────────
# 新增 .TW = 上市, .TWO = 上櫃
DEFAULT_STOCK_POOL = [
    # 半導體/電子
    "2330.TW",  # 台積電
    "2303.TW",  # 聯電
    "2308.TW",  # 台達電
    "2317.TW",  # 鴻海
    "2382.TW",  # 廣達
    "2395.TW",  # 研華
    "2454.TW",  # 聯發科
    "2379.TW",  # 瑞昱
    "2337.TW",  # 旺宏
    "2344.TW",  # 華邦電
    "3711.TW",  # 日月光投控
    "2301.TW",  # 光寶科
    "2356.TW",  # 英業達
    "2360.TW",  # 致茂
    "3034.TW",  # 聯詠
    "2408.TW",  # 南亞科
    "2412.TW",  # 中華電
    "3008.TW",  # 大立光
    "4938.TW",  # 和碩
    "2327.TW",  # 國巨
    # 金融
    "2881.TW",  # 富邦金
    "2882.TW",  # 國泰金
    "2886.TW",  # 兆豐金
    "2891.TW",  # 中信金
    "2892.TW",  # 第一金
    "2884.TW",  # 玉山金
    "2883.TW",  # 開發金
    "2885.TW",  # 元大金
    "5880.TW",  # 合庫金
    "2890.TW",  # 永豐金
    # 傳統產業
    "1301.TW",  # 台塑
    "1303.TW",  # 南亞
    "1326.TW",  # 台化
    "2002.TW",  # 中鋼
    "1101.TW",  # 台泥
    "2207.TW",  # 和泰車
    "2105.TW",  # 正新
    "1216.TW",  # 統一
    "2912.TW",  # 統一超
    "2103.TW",  # 台橡
    # 電信/其他
    "4904.TW",  # 遠傳
    "3045.TW",  # 台灣大
    "2409.TW",  # 友達
    "2498.TW",  # 宏達電
    "2357.TW",  # 華碩
    "2353.TW",  # 宏碁
    "9910.TW",  # 豐泰
    "6415.TW",  # 矽力-KY
    "2376.TW",  # 技嘉
    "2377.TW",  # 微星
]

# ─── 模型超參數 ──────────────────────────────────────────────
XGBOOST_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "use_label_encoder": False,
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1,
}

LGBM_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "num_leaves": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 20,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

# ─── 回測設定 ────────────────────────────────────────────────
BACKTEST_CONFIG = {
    "initial_capital": 1_000_000,   # 初始資金 (TWD)
    "commission_rate": 0.001425,    # 買賣手續費 (0.1425%)
    "tax_rate": 0.003,              # 證交稅 (0.3%，賣方)
    "slippage": 0.001,              # 滑價假設 (0.1%)
    "max_positions": 10,            # 最大持股數
    "position_size": 0.1,           # 每筆最大部位比例 (10%)
    "stop_loss": -0.07,             # 停損 (-7%)
    "take_profit": 0.15,            # 停利 (+15%)
}
