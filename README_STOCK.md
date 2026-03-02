# 台股 AI 預測選股系統

## 系統架構

```
taiwan_stock/
├── config.py               # 全域設定 (股票池、模型參數、回測參數)
├── main.py                 # CLI 入口
├── data/
│   └── fetcher.py          # 資料抓取 (Yahoo Finance / TWSE)
├── features/
│   └── technical.py        # 60+ 技術指標特徵工程
├── models/
│   └── predictor.py        # ML 集成模型 (XGBoost + LightGBM + RF)
├── backtest/
│   └── engine.py           # 事件驅動回測引擎
├── screener/
│   └── screener.py         # 多層選股篩選器
└── dashboard/
    └── app.py              # Streamlit 互動式儀表板
```

## 安裝

```bash
pip install -r requirements.txt
```

## 使用方式

### 1. 啟動 Web 儀表板（推薦）
```bash
streamlit run taiwan_stock/dashboard/app.py
```
或
```bash
python -m taiwan_stock.main --mode dashboard
```

### 2. 命令列快速選股
```bash
python -m taiwan_stock.main --mode screen --min-prob 0.65 --top-n 10
```

### 3. 執行回測
```bash
python -m taiwan_stock.main --mode backtest --period 3y --buy-threshold 0.65
```

### 4. 訓練並儲存模型
```bash
python -m taiwan_stock.main --mode train --period 3y --predict-days 10
```

## 系統特色

### AI 預測引擎
- **集成模型**: XGBoost + LightGBM + RandomForest
- **特徵數量**: 60+ 個技術指標
- **訓練方式**: TimeSeriesSplit 5-Fold 交叉驗證（避免未來洩漏）
- **預測目標**: 未來 10 個交易日上漲 ≥ 3%（可調整）

### 技術指標涵蓋
| 類別 | 指標 |
|------|------|
| 趨勢 | MA5/10/20/60/120, EMA, MACD, ADX, PDI, NDI |
| 震盪 | RSI(6/14/28), KD, CCI, Williams %R, MFI |
| 波動 | Bollinger Bands, ATR, Keltner Channel |
| 成交量 | OBV, VWAP, 量比, CMF |
| 統計 | 報酬率, 波動度, 動能Z-score, 高低點距離 |

### 回測引擎
- **交易成本**: 手續費 0.1425% + 證交稅 0.3%
- **滑價假設**: 0.1%
- **風控機制**: 停損(-7%) / 停利(+15%)
- **績效指標**: 夏普比率, 最大回撤, Calmar Ratio, 勝率, 獲利因子

### 選股流程
1. 抓取 50 支台股 3 年歷史資料
2. 計算 60+ 技術指標
3. ML 模型預測上漲機率 ≥ 60%
4. 多層技術過濾（趨勢多頭 + RSI 未超買 + 成交量正常 + ADX 有趨勢）
5. 綜合評分排名（ML 機率 50% + 技術評分 50%）

## CLI 參數說明

```
--mode          執行模式 [screen|backtest|train|dashboard]
--period        歷史資料期間 [1y|2y|3y|5y] (預設: 3y)
--predict-days  預測天數 (預設: 10)
--rise-threshold 上漲門檻，小數 (預設: 0.03)
--min-prob      最低 ML 機率門檻 (預設: 0.60)
--top-n         顯示前 N 名 (預設: 10)
--buy-threshold 回測買入機率門檻 (預設: 0.60)
--sell-threshold 回測賣出機率門檻 (預設: 0.40)
--port          Dashboard 連接埠 (預設: 8501)
```

## 注意事項
- 本系統僅供學術研究與技術驗證，**不構成任何投資建議**
- 歷史績效不代表未來表現
- 台股交易時間: 週一至週五 09:00~13:30 (UTC+8)
