"""
Streamlit 互動式儀表板
啟動方式: streamlit run taiwan_stock/dashboard/app.py
"""

import logging
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from pathlib import Path

# ─── 頁面基本設定 ─────────────────────────────────────────────
st.set_page_config(
    page_title="台股 AI 預測選股系統",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── 延遲匯入（避免 Streamlit 初始化問題）─────────────────────
@st.cache_resource(show_spinner="載入模組...")
def load_modules():
    from taiwan_stock.data.fetcher import fetch_stock_data, fetch_taiex
    from taiwan_stock.features.technical import compute_all_features
    from taiwan_stock.models.predictor import StockPredictor, create_labels
    from taiwan_stock.screener.screener import StockScreener
    from taiwan_stock.backtest.engine import BacktestEngine, format_metrics_table
    from taiwan_stock.config import DEFAULT_STOCK_POOL, BACKTEST_CONFIG
    return {
        "fetch_stock": fetch_stock_data,
        "fetch_taiex": fetch_taiex,
        "compute_features": compute_all_features,
        "StockPredictor": StockPredictor,
        "create_labels": create_labels,
        "StockScreener": StockScreener,
        "BacktestEngine": BacktestEngine,
        "format_metrics": format_metrics_table,
        "DEFAULT_STOCK_POOL": DEFAULT_STOCK_POOL,
        "BACKTEST_CONFIG": BACKTEST_CONFIG,
    }

modules = load_modules()

# ─── 側邊欄設定 ──────────────────────────────────────────────
st.sidebar.title("⚙️ 系統設定")
page = st.sidebar.radio(
    "選擇功能頁面",
    ["🏠 首頁總覽", "🔍 選股篩選", "📊 個股分析", "🔄 回測引擎", "🧠 模型訓練"],
)

st.sidebar.divider()
st.sidebar.subheader("選股參數")
min_prob = st.sidebar.slider("最低 ML 上漲機率", 0.50, 0.90, 0.60, 0.05)
predict_days = st.sidebar.selectbox("預測天數", [5, 10, 20], index=1)
rise_threshold = st.sidebar.slider("上漲門檻 (%)", 2, 8, 3) / 100
top_n = st.sidebar.slider("選股數量", 5, 20, 10)

st.sidebar.divider()
st.sidebar.subheader("資料設定")
data_period = st.sidebar.selectbox("歷史資料期間", ["1y", "2y", "3y", "5y"], index=2)

# ─── 快取資料函式 ─────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner="抓取股票資料...")
def get_stock_data(ticker: str, period: str = "3y"):
    return modules["fetch_stock"](ticker, period=period)


@st.cache_data(ttl=3600, show_spinner="計算技術指標...")
def get_features(ticker: str, period: str = "3y"):
    df = get_stock_data(ticker, period)
    if df.empty:
        return pd.DataFrame()
    return modules["compute_features"](df, ticker)


@st.cache_resource(show_spinner="訓練 AI 模型...")
def get_trained_screener(period: str, min_prob: float, predict_d: int, rise_t: float):
    screener = modules["StockScreener"](
        predictor=modules["StockPredictor"](
            predict_days=predict_d,
            rise_threshold=rise_t,
        )
    )
    screener.load_data(period=period)
    screener.train_model()
    screener.generate_signals()
    return screener


# ─── 頁面: 首頁總覽 ──────────────────────────────────────────
if page == "🏠 首頁總覽":
    st.title("📈 台股 AI 預測選股系統")
    st.caption(f"更新時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    st.markdown("""
    ### 系統架構
    本系統透過三大核心模組協同運作：

    | 模組 | 說明 |
    |------|------|
    | **資料爬蟲** | 從 Yahoo Finance / TWSE 即時抓取台股 OHLCV 資料 |
    | **AI 預測引擎** | XGBoost + LightGBM + RandomForest 集成模型，60+ 技術指標特徵 |
    | **回測引擎** | 事件驅動式回測，含手續費(0.1425%)、證交稅(0.3%)、停損/停利 |

    ### 使用方式
    1. 前往「**模型訓練**」頁面，選擇參數後點擊「開始訓練」
    2. 訓練完成後，到「**選股篩選**」查看近期看漲股票
    3. 點擊個股深入分析技術指標
    4. 使用「**回測引擎**」驗證策略歷史績效
    """)

    # 大盤指數
    st.subheader("大盤指數 (台灣加權)")
    try:
        taiex = get_stock_data("^TWII", period="1y")
        if not taiex.empty:
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=taiex.index,
                open=taiex["Open"], high=taiex["High"],
                low=taiex["Low"], close=taiex["Close"],
                name="TAIEX",
            ))
            fig.update_layout(
                height=400, xaxis_rangeslider_visible=False,
                title="台灣加權股價指數 (近 1 年)"
            )
            st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"大盤資料載入失敗: {e}")


# ─── 頁面: 選股篩選 ──────────────────────────────────────────
elif page == "🔍 選股篩選":
    st.title("🔍 AI 選股篩選")
    st.info(f"篩選條件: ML 上漲機率 ≥ {min_prob:.0%}，預測 {predict_days} 個交易日後漲幅 ≥ {rise_threshold:.0%}")

    if st.button("🚀 開始篩選 (可能需要幾分鐘)", type="primary"):
        with st.spinner("正在訓練模型並篩選股票..."):
            try:
                screener = get_trained_screener(data_period, min_prob, predict_days, rise_threshold)
                results = screener.screen(min_prob=min_prob)

                if results.empty:
                    st.warning("目前無符合條件的股票，可嘗試降低篩選門檻")
                else:
                    st.success(f"找到 {len(results)} 支符合條件的股票！")
                    st.session_state["screening_results"] = results
                    st.session_state["screener"] = screener
            except Exception as e:
                st.error(f"篩選失敗: {e}")
                st.exception(e)

    if "screening_results" in st.session_state:
        results = st.session_state["screening_results"]
        top = results.head(top_n)

        st.subheader(f"前 {top_n} 名選股結果")

        # 顏色標記
        def color_prob(val):
            if isinstance(val, float):
                if val >= 0.7:
                    return "background-color: #90EE90"
                elif val >= 0.6:
                    return "background-color: #FFFFE0"
            return ""

        display_cols = ["rank", "ticker", "ml_prob", "score", "close",
                        "RSI14", "MACD_hist", "volume_ratio", "ADX", "ret_5d", "date"]
        disp = top[[c for c in display_cols if c in top.columns]].copy()
        disp["ml_prob"] = (disp["ml_prob"] * 100).round(1).astype(str) + "%"
        disp["score"] = disp["score"].round(3)
        disp["RSI14"] = disp["RSI14"].round(1)
        disp["ret_5d"] = (disp["ret_5d"] * 100).round(2).astype(str) + "%"

        st.dataframe(disp, use_container_width=True)

        # 機率分佈圖
        fig = px.bar(
            top, x="ticker", y="ml_prob",
            color="score", color_continuous_scale="Greens",
            title="各股 AI 上漲機率",
            labels={"ml_prob": "上漲機率", "ticker": "股票"},
        )
        fig.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)

        # 下載 CSV
        csv = results.to_csv(index=False, encoding="utf-8-sig")
        st.download_button(
            "📥 下載完整選股結果 CSV",
            csv,
            f"stock_picks_{datetime.now().strftime('%Y%m%d')}.csv",
            "text/csv",
        )


# ─── 頁面: 個股分析 ──────────────────────────────────────────
elif page == "📊 個股分析":
    st.title("📊 個股技術分析")

    col1, col2 = st.columns([3, 1])
    with col1:
        ticker_input = st.text_input("輸入股票代號 (如 2330.TW)", "2330.TW")
    with col2:
        analyze_btn = st.button("🔍 分析", type="primary")

    if analyze_btn or ticker_input:
        ticker = ticker_input.strip().upper()
        if not ticker.endswith(".TW") and not ticker.endswith(".TWO"):
            ticker = ticker + ".TW"

        with st.spinner(f"分析 {ticker}..."):
            df = get_features(ticker, data_period)

        if df.empty:
            st.error(f"無法取得 {ticker} 的資料")
        else:
            latest = df.iloc[-1]
            prev = df.iloc[-2] if len(df) > 1 else latest

            # KPI 指標卡
            kpi_cols = st.columns(5)
            close_val = latest.get("Close", 0)
            prev_close = prev.get("Close", close_val)
            chg = (close_val - prev_close) / prev_close if prev_close else 0
            kpi_cols[0].metric("收盤價", f"{close_val:.2f}", f"{chg:+.2%}")
            kpi_cols[1].metric("RSI(14)", f"{latest.get('RSI14', 0):.1f}")
            kpi_cols[2].metric("ADX", f"{latest.get('ADX', 0):.1f}")
            kpi_cols[3].metric("量比", f"{latest.get('volume_ratio', 1):.2f}x")
            kpi_cols[4].metric("BB位置", f"{latest.get('BB_position', 0.5):.2%}")

            # 蠟燭圖 + 技術指標
            fig = make_subplots(
                rows=4, cols=1, shared_xaxes=True,
                row_heights=[0.45, 0.20, 0.20, 0.15],
                subplot_titles=["K 線 + 均線", "MACD", "RSI", "成交量"],
            )

            # K 線
            fig.add_trace(go.Candlestick(
                x=df.index, open=df["Open"], high=df["High"],
                low=df["Low"], close=df["Close"], name="K線",
            ), row=1, col=1)

            for ma_col, color in [("MA5", "orange"), ("MA20", "blue"), ("MA60", "purple")]:
                if ma_col in df.columns:
                    fig.add_trace(go.Scatter(
                        x=df.index, y=df[ma_col], name=ma_col,
                        line=dict(color=color, width=1),
                    ), row=1, col=1)

            if "BB_upper" in df.columns:
                fig.add_trace(go.Scatter(
                    x=df.index, y=df["BB_upper"], name="BB上軌",
                    line=dict(color="gray", width=1, dash="dash"), opacity=0.5,
                ), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=df.index, y=df["BB_lower"], name="BB下軌",
                    line=dict(color="gray", width=1, dash="dash"),
                    fill="tonexty", fillcolor="rgba(128,128,128,0.05)", opacity=0.5,
                ), row=1, col=1)

            # MACD
            if "MACD" in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="blue")), row=2, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df["MACD_signal"], name="Signal", line=dict(color="red")), row=2, col=1)
                colors = ["green" if v >= 0 else "red" for v in df["MACD_hist"].fillna(0)]
                fig.add_trace(go.Bar(x=df.index, y=df["MACD_hist"], name="Histogram", marker_color=colors), row=2, col=1)

            # RSI
            if "RSI14" in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df["RSI14"], name="RSI14", line=dict(color="purple")), row=3, col=1)
                fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
                fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)

            # 成交量
            colors_vol = ["green" if c >= o else "red"
                          for c, o in zip(df["Close"].fillna(0), df["Open"].fillna(0))]
            fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=colors_vol), row=4, col=1)

            fig.update_layout(
                height=800, xaxis_rangeslider_visible=False,
                title=f"{ticker} 技術分析圖",
                legend=dict(orientation="h"),
            )
            st.plotly_chart(fig, use_container_width=True)

            # 技術指標表
            st.subheader("技術指標摘要")
            indicators = {
                "均線": {
                    "MA5": latest.get("MA5", np.nan),
                    "MA20": latest.get("MA20", np.nan),
                    "MA60": latest.get("MA60", np.nan),
                    "MA5>MA20": "✅" if latest.get("MA5_above_MA20") else "❌",
                    "MA20>MA60": "✅" if latest.get("MA20_above_MA60") else "❌",
                },
                "震盪": {
                    "RSI6": round(latest.get("RSI6", 0), 1),
                    "RSI14": round(latest.get("RSI14", 0), 1),
                    "K": round(latest.get("K", 0), 1),
                    "D": round(latest.get("D", 0), 1),
                    "KD金叉": "✅" if latest.get("KD_golden_cross") else "—",
                },
                "趨勢": {
                    "ADX": round(latest.get("ADX", 0), 1),
                    "多頭趨勢": "✅" if latest.get("bullish_trend") else "❌",
                    "突破20日高": "✅" if latest.get("breakout_20d") else "—",
                },
                "成交量": {
                    "量比": round(latest.get("volume_ratio", 1), 2),
                    "OBV>均線": "✅" if latest.get("OBV_above_MA") else "❌",
                    "CMF": round(latest.get("CMF", 0), 4),
                    "MFI": round(latest.get("MFI", 50), 1),
                },
            }
            for section, vals in indicators.items():
                with st.expander(section, expanded=True):
                    cols = st.columns(len(vals))
                    for i, (k, v) in enumerate(vals.items()):
                        cols[i].metric(k, v)


# ─── 頁面: 回測引擎 ──────────────────────────────────────────
elif page == "🔄 回測引擎":
    st.title("🔄 策略回測引擎")

    st.subheader("回測參數設定")
    bt_col1, bt_col2, bt_col3 = st.columns(3)
    with bt_col1:
        init_capital = st.number_input("初始資金 (TWD)", 100000, 10000000, 1000000, 100000)
        max_positions = st.number_input("最大持股數", 3, 20, 10)
    with bt_col2:
        buy_threshold = st.slider("買入機率門檻", 0.50, 0.90, 0.60, 0.05)
        sell_threshold = st.slider("賣出機率門檻", 0.30, 0.60, 0.40, 0.05)
    with bt_col3:
        stop_loss = st.slider("停損 (%)", -15, -3, -7) / 100
        take_profit = st.slider("停利 (%)", 5, 30, 15) / 100

    if st.button("🚀 執行回測", type="primary"):
        if "screener" not in st.session_state:
            st.warning("請先到「選股篩選」頁面完成模型訓練！")
        else:
            with st.spinner("回測中..."):
                try:
                    screener = st.session_state["screener"]
                    config = {
                        **modules["BACKTEST_CONFIG"],
                        "initial_capital": init_capital,
                        "max_positions": max_positions,
                        "stop_loss": stop_loss,
                        "take_profit": take_profit,
                    }
                    engine = modules["BacktestEngine"](config=config)
                    bt_results = engine.run(
                        screener.price_data,
                        screener.signals,
                        buy_threshold=buy_threshold,
                        sell_threshold=sell_threshold,
                    )
                    st.session_state["bt_results"] = bt_results
                    st.success("回測完成！")
                except Exception as e:
                    st.error(f"回測失敗: {e}")
                    st.exception(e)

    if "bt_results" in st.session_state:
        m = st.session_state["bt_results"]
        equity_df = m.get("equity_curve", pd.DataFrame())
        trades = m.get("trades", [])

        # KPI
        kpi_cols = st.columns(4)
        kpi_cols[0].metric("總報酬率", f"{m['total_return']:.2%}")
        kpi_cols[1].metric("年化報酬", f"{m['annual_return']:.2%}")
        kpi_cols[2].metric("夏普比率", f"{m['sharpe_ratio']:.3f}")
        kpi_cols[3].metric("最大回撤", f"{m['max_drawdown']:.2%}")

        kpi_cols2 = st.columns(4)
        kpi_cols2[0].metric("勝率", f"{m['win_rate']:.2%}")
        kpi_cols2[1].metric("獲利因子", f"{m['profit_factor']:.3f}")
        kpi_cols2[2].metric("總交易筆數", m['total_trades'])
        kpi_cols2[3].metric("平均持倉天數", f"{m['avg_holding_days']:.1f}")

        # 淨值曲線
        if not equity_df.empty:
            fig_eq = go.Figure()
            fig_eq.add_trace(go.Scatter(
                x=equity_df.index, y=equity_df["equity"],
                mode="lines", name="策略淨值", line=dict(color="green"),
                fill="tozeroy", fillcolor="rgba(0,128,0,0.05)",
            ))
            # 加入基準線（初始資金）
            fig_eq.add_hline(
                y=init_capital, line_dash="dash",
                line_color="gray", annotation_text="初始資金"
            )
            fig_eq.update_layout(
                title="策略淨值曲線",
                yaxis_title="資產 (TWD)",
                height=400,
            )
            st.plotly_chart(fig_eq, use_container_width=True)

            # 回撤圖
            rolling_max = equity_df["equity"].cummax()
            drawdown_pct = (equity_df["equity"] - rolling_max) / rolling_max
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(
                x=equity_df.index, y=drawdown_pct * 100,
                mode="lines", name="回撤 (%)",
                fill="tozeroy", fillcolor="rgba(255,0,0,0.1)",
                line=dict(color="red"),
            ))
            fig_dd.update_layout(title="策略回撤", yaxis_title="回撤 (%)", height=250)
            st.plotly_chart(fig_dd, use_container_width=True)

        # 交易明細
        if trades:
            st.subheader("交易明細")
            trade_data = [{
                "股票": t.ticker,
                "買入日": t.entry_date.date(),
                "買入價": f"{t.entry_price:.2f}",
                "賣出日": t.exit_date.date() if t.exit_date else "-",
                "賣出價": f"{t.exit_price:.2f}" if t.exit_price else "-",
                "張數": t.shares // 1000,
                "損益": f"{t.pnl:,.0f}",
                "損益率": f"{t.pnl_pct:.2%}",
                "原因": t.exit_reason,
                "持倉天數": t.holding_days,
            } for t in trades]
            st.dataframe(pd.DataFrame(trade_data), use_container_width=True)


# ─── 頁面: 模型訓練 ──────────────────────────────────────────
elif page == "🧠 模型訓練":
    st.title("🧠 AI 模型訓練")

    st.info("""
    **訓練說明:**
    - 系統使用 **XGBoost + LightGBM + RandomForest** 集成模型
    - 特徵: 60+ 個技術指標（趨勢/震盪/波動/成交量/統計）
    - 訓練方式: 時序交叉驗證 (TimeSeriesSplit, 5-Fold)
    - 避免未來資料洩漏
    """)

    if st.button("🚀 開始訓練模型", type="primary"):
        progress = st.progress(0, text="初始化...")
        try:
            progress.progress(10, text="抓取資料中...")
            screener = modules["StockScreener"](
                predictor=modules["StockPredictor"](
                    predict_days=predict_days,
                    rise_threshold=rise_threshold,
                )
            )
            screener.load_data(period=data_period)

            progress.progress(50, text="訓練 AI 模型中...")
            metrics = screener.train_model()

            progress.progress(80, text="生成預測信號中...")
            screener.generate_signals()

            progress.progress(100, text="完成！")
            st.session_state["screener"] = screener
            st.success("模型訓練完成！")

            # 顯示 CV 指標
            st.subheader("交叉驗證績效")
            cv_data = {
                metric: {
                    "平均": f"{vals['mean']:.4f}",
                    "標準差": f"{vals['std']:.4f}",
                }
                for metric, vals in metrics.items()
            }
            st.table(pd.DataFrame(cv_data).T)

            # 特徵重要性
            if screener.predictor.feature_importance_ is not None:
                st.subheader("Top 20 重要特徵")
                top_feat = screener.predictor.get_top_features(20)
                fig_feat = px.bar(
                    x=top_feat.values, y=top_feat.index,
                    orientation="h",
                    title="特徵重要性排名",
                    labels={"x": "重要性", "y": "特徵"},
                    color=top_feat.values,
                    color_continuous_scale="Blues",
                )
                fig_feat.update_layout(height=600, yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_feat, use_container_width=True)

        except Exception as e:
            st.error(f"訓練失敗: {e}")
            st.exception(e)
        finally:
            progress.empty()
