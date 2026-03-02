"""
台股 AI 預測選股系統 - 命令列入口
用法:
    python -m taiwan_stock.main --mode screen           # 快速選股
    python -m taiwan_stock.main --mode backtest          # 執行回測
    python -m taiwan_stock.main --mode train             # 訓練並儲存模型
    python -m taiwan_stock.main --mode dashboard         # 啟動 Web 儀表板
"""

import sys
import argparse
import logging
from pathlib import Path

# ─── 日誌設定 ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("taiwan_stock.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def run_screen(args):
    """執行選股篩選"""
    from taiwan_stock.screener.screener import StockScreener
    from taiwan_stock.models.predictor import StockPredictor

    screener = StockScreener(
        predictor=StockPredictor(
            predict_days=args.predict_days,
            rise_threshold=args.rise_threshold,
        )
    )
    results = screener.full_pipeline(
        period=args.period,
        min_prob=args.min_prob,
        save_model=True,
    )
    screener.print_report(n=args.top_n)

    # 儲存結果
    from datetime import datetime
    Path("taiwan_stock/reports").mkdir(exist_ok=True)
    output = f"taiwan_stock/reports/picks_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    results.to_csv(output, index=False, encoding="utf-8-sig")
    logger.info(f"Results saved: {output}")


def run_backtest(args):
    """執行回測"""
    from taiwan_stock.screener.screener import StockScreener
    from taiwan_stock.models.predictor import StockPredictor
    from taiwan_stock.backtest.engine import BacktestEngine, format_metrics_table
    from taiwan_stock.config import BACKTEST_CONFIG

    screener = StockScreener(
        predictor=StockPredictor(
            predict_days=args.predict_days,
            rise_threshold=args.rise_threshold,
        )
    )
    screener.load_data(period=args.period)
    screener.train_model()
    screener.generate_signals()

    config = {**BACKTEST_CONFIG}
    engine = BacktestEngine(config=config)
    metrics = engine.run(
        screener.price_data,
        screener.signals,
        buy_threshold=args.buy_threshold,
        sell_threshold=args.sell_threshold,
    )
    print(format_metrics_table(metrics))


def run_train(args):
    """訓練並儲存模型"""
    from taiwan_stock.screener.screener import StockScreener
    from taiwan_stock.models.predictor import StockPredictor

    screener = StockScreener(
        predictor=StockPredictor(
            predict_days=args.predict_days,
            rise_threshold=args.rise_threshold,
        )
    )
    screener.load_data(period=args.period)
    metrics = screener.train_model()
    model_path = screener.predictor.save()
    logger.info(f"Model saved to: {model_path}")
    for k, v in metrics.items():
        print(f"  {k}: {v['mean']:.4f} ± {v['std']:.4f}")


def run_dashboard(args):
    """啟動 Streamlit 儀表板"""
    import subprocess
    dashboard_path = Path(__file__).parent / "dashboard" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(dashboard_path), "--server.port", str(args.port)]
    logger.info(f"Starting dashboard at http://localhost:{args.port}")
    subprocess.run(cmd)


def main():
    parser = argparse.ArgumentParser(description="台股 AI 預測選股系統")
    parser.add_argument("--mode", choices=["screen", "backtest", "train", "dashboard"],
                        default="screen", help="執行模式")
    parser.add_argument("--period", default="3y", choices=["1y", "2y", "3y", "5y"],
                        help="歷史資料期間")
    parser.add_argument("--predict-days", type=int, default=10, help="預測天數")
    parser.add_argument("--rise-threshold", type=float, default=0.03, help="上漲門檻 (小數)")
    parser.add_argument("--min-prob", type=float, default=0.60, help="最低 ML 機率門檻")
    parser.add_argument("--top-n", type=int, default=10, help="顯示前 N 名")
    parser.add_argument("--buy-threshold", type=float, default=0.60, help="回測買入機率門檻")
    parser.add_argument("--sell-threshold", type=float, default=0.40, help="回測賣出機率門檻")
    parser.add_argument("--port", type=int, default=8501, help="Dashboard 連接埠")

    args = parser.parse_args()
    logger.info(f"台股 AI 系統啟動 | mode={args.mode}")

    if args.mode == "screen":
        run_screen(args)
    elif args.mode == "backtest":
        run_backtest(args)
    elif args.mode == "train":
        run_train(args)
    elif args.mode == "dashboard":
        run_dashboard(args)


if __name__ == "__main__":
    main()
