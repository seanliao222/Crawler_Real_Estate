"""
回測引擎
- 事件驅動式模擬，每個交易日逐一執行
- 支援多空部位、停損停利、滑價、手續費
- 輸出: 淨值曲線、各項績效指標、交易明細
"""

import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import datetime

from taiwan_stock.config import BACKTEST_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    """單筆交易記錄"""
    ticker: str
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    shares: int = 0
    side: str = "long"           # 'long' / 'short'
    stop_loss: float = 0.0
    take_profit: float = 0.0
    exit_reason: str = ""        # 'stop_loss' / 'take_profit' / 'predict' / 'eod'
    pnl: float = 0.0
    pnl_pct: float = 0.0
    holding_days: int = 0
    commission: float = 0.0

    def close(self, exit_date, exit_price, reason: str, config: dict):
        self.exit_date = exit_date
        self.exit_price = exit_price
        self.exit_reason = reason
        self.holding_days = (exit_date - self.entry_date).days

        # 手續費與稅
        buy_comm = self.entry_price * self.shares * config["commission_rate"]
        sell_comm = exit_price * self.shares * config["commission_rate"]
        sell_tax = exit_price * self.shares * config["tax_rate"]
        self.commission = buy_comm + sell_comm + sell_tax

        gross_pnl = (exit_price - self.entry_price) * self.shares
        self.pnl = gross_pnl - self.commission
        self.pnl_pct = self.pnl / (self.entry_price * self.shares)


class Portfolio:
    """投資組合管理器"""

    def __init__(self, config: dict = None):
        self.config = config or BACKTEST_CONFIG
        self.cash = self.config["initial_capital"]
        self.positions: Dict[str, Trade] = {}    # 持有中部位
        self.closed_trades: List[Trade] = []
        self.equity_curve: List[dict] = []
        self.max_positions = self.config["max_positions"]
        self.position_size = self.config["position_size"]

    @property
    def total_equity(self) -> float:
        """計算當前總資產"""
        position_value = sum(
            t.entry_price * t.shares for t in self.positions.values()
        )
        return self.cash + position_value

    def can_open(self, ticker: str) -> bool:
        """是否可以新開部位"""
        return (
            ticker not in self.positions
            and len(self.positions) < self.max_positions
        )

    def open_position(
        self,
        ticker: str,
        date: pd.Timestamp,
        price: float,
        stop_loss_pct: float = None,
        take_profit_pct: float = None,
    ) -> Optional[Trade]:
        """開新部位"""
        if not self.can_open(ticker):
            return None

        sl = stop_loss_pct or self.config["stop_loss"]
        tp = take_profit_pct or self.config["take_profit"]

        # 滑價調整 (實際買入價略高)
        exec_price = price * (1 + self.config["slippage"])

        # 計算部位大小
        budget = self.total_equity * self.position_size
        shares = int(budget / exec_price / 1000) * 1000  # 台股整股 1000 股
        if shares == 0:
            shares = 1000  # 至少 1 張

        cost = exec_price * shares
        commission = cost * self.config["commission_rate"]
        total_cost = cost + commission

        if total_cost > self.cash:
            logger.debug(f"Insufficient cash for {ticker}: need {total_cost:.0f}, have {self.cash:.0f}")
            return None

        self.cash -= total_cost

        trade = Trade(
            ticker=ticker,
            entry_date=date,
            entry_price=exec_price,
            shares=shares,
            stop_loss=exec_price * (1 + sl),
            take_profit=exec_price * (1 + tp),
        )
        self.positions[ticker] = trade
        logger.debug(f"BUY {ticker}: {shares} shares @ {exec_price:.2f}, cost={total_cost:.0f}")
        return trade

    def close_position(
        self,
        ticker: str,
        date: pd.Timestamp,
        price: float,
        reason: str = "signal",
    ) -> Optional[Trade]:
        """平倉"""
        if ticker not in self.positions:
            return None

        trade = self.positions.pop(ticker)
        exec_price = price * (1 - self.config["slippage"])
        trade.close(date, exec_price, reason, self.config)

        proceeds = exec_price * trade.shares
        tax = proceeds * self.config["tax_rate"]
        commission = proceeds * self.config["commission_rate"]
        self.cash += proceeds - tax - commission

        self.closed_trades.append(trade)
        logger.debug(
            f"SELL {ticker}: @ {exec_price:.2f}, PnL={trade.pnl:.0f} ({trade.pnl_pct:.2%}), reason={reason}"
        )
        return trade

    def update_equity(self, date: pd.Timestamp, price_dict: dict):
        """更新每日淨值（用當日收盤價）"""
        position_value = 0
        for ticker, trade in self.positions.items():
            px = price_dict.get(ticker, trade.entry_price)
            position_value += px * trade.shares

        total = self.cash + position_value
        self.equity_curve.append({
            "date": date,
            "equity": total,
            "cash": self.cash,
            "position_value": position_value,
            "n_positions": len(self.positions),
        })


# ─── 回測引擎主體 ─────────────────────────────────────────────

class BacktestEngine:
    """
    台股回測引擎

    使用方式:
        engine = BacktestEngine(config=BACKTEST_CONFIG)
        results = engine.run(price_data, signals)
    """

    def __init__(self, config: dict = None):
        self.config = config or BACKTEST_CONFIG
        self.portfolio: Optional[Portfolio] = None

    def run(
        self,
        price_data: Dict[str, pd.DataFrame],
        signals: Dict[str, pd.Series],
        buy_threshold: float = 0.6,
        sell_threshold: float = 0.4,
    ) -> dict:
        """
        執行回測

        Args:
            price_data: {ticker: OHLCV DataFrame}
            signals: {ticker: 上漲機率 Series (index=date)}
            buy_threshold: 買入信號閾值
            sell_threshold: 賣出信號閾值

        Returns:
            績效指標 dict
        """
        self.portfolio = Portfolio(self.config)

        # 取得所有交易日
        all_dates = sorted(set(
            date for df in price_data.values() for date in df.index
        ))

        logger.info(f"Backtesting: {len(all_dates)} trading days, {len(price_data)} stocks")

        for date in all_dates:
            # 取得當日各股收盤價
            price_dict = {}
            for ticker, df in price_data.items():
                if date in df.index:
                    price_dict[ticker] = df.loc[date, "Close"]

            # ── 停損 / 停利 檢查 ──────────────────────────
            for ticker in list(self.portfolio.positions.keys()):
                trade = self.portfolio.positions[ticker]
                px = price_dict.get(ticker)
                if px is None:
                    continue

                if px <= trade.stop_loss:
                    self.portfolio.close_position(ticker, date, px, "stop_loss")
                elif px >= trade.take_profit:
                    self.portfolio.close_position(ticker, date, px, "take_profit")

            # ── 賣出信號 ──────────────────────────────────
            for ticker in list(self.portfolio.positions.keys()):
                sig = signals.get(ticker)
                if sig is None or date not in sig.index:
                    continue
                prob = sig.loc[date]
                px = price_dict.get(ticker)
                if px and prob < sell_threshold:
                    self.portfolio.close_position(ticker, date, px, "signal")

            # ── 買入信號 ──────────────────────────────────
            for ticker, sig in signals.items():
                if date not in sig.index:
                    continue
                prob = sig.loc[date]
                px = price_dict.get(ticker)
                if px and prob >= buy_threshold and self.portfolio.can_open(ticker):
                    self.portfolio.open_position(ticker, date, px)

            # ── 更新淨值 ──────────────────────────────────
            self.portfolio.update_equity(date, price_dict)

        # 強制平倉（最後一天）
        last_date = all_dates[-1]
        for ticker in list(self.portfolio.positions.keys()):
            px = price_dict.get(ticker, self.portfolio.positions[ticker].entry_price)
            self.portfolio.close_position(ticker, last_date, px, "eod")

        return self._compute_metrics()

    def _compute_metrics(self) -> dict:
        """計算績效指標"""
        equity_df = pd.DataFrame(self.portfolio.equity_curve).set_index("date")
        equity = equity_df["equity"]
        trades = self.portfolio.closed_trades
        initial = self.config["initial_capital"]

        # 報酬
        total_return = (equity.iloc[-1] / initial - 1) if len(equity) > 0 else 0
        trading_days = len(equity)
        annual_return = (1 + total_return) ** (252 / max(trading_days, 1)) - 1

        # 每日報酬
        daily_ret = equity.pct_change().dropna()
        sharpe = (
            daily_ret.mean() / daily_ret.std() * np.sqrt(252)
            if daily_ret.std() > 0 else 0
        )

        # 最大回撤
        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / rolling_max
        max_drawdown = drawdown.min()

        # Calmar Ratio
        calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

        # 勝率
        if trades:
            winners = [t for t in trades if t.pnl > 0]
            losers = [t for t in trades if t.pnl <= 0]
            win_rate = len(winners) / len(trades)
            avg_win = np.mean([t.pnl_pct for t in winners]) if winners else 0
            avg_loss = np.mean([t.pnl_pct for t in losers]) if losers else 0
            profit_factor = (
                abs(sum(t.pnl for t in winners)) / (abs(sum(t.pnl for t in losers)) + 1e-8)
            )
            avg_holding = np.mean([t.holding_days for t in trades])
        else:
            win_rate = avg_win = avg_loss = profit_factor = avg_holding = 0

        metrics = {
            "initial_capital": initial,
            "final_equity": equity.iloc[-1] if len(equity) > 0 else initial,
            "total_return": total_return,
            "annual_return": annual_return,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_drawdown,
            "calmar_ratio": calmar,
            "win_rate": win_rate,
            "avg_win_pct": avg_win,
            "avg_loss_pct": avg_loss,
            "profit_factor": profit_factor,
            "total_trades": len(trades),
            "avg_holding_days": avg_holding,
            "equity_curve": equity_df,
            "trades": trades,
        }

        self._log_metrics(metrics)
        return metrics

    def _log_metrics(self, m: dict):
        logger.info("=" * 50)
        logger.info("📊 回測績效報告")
        logger.info("=" * 50)
        logger.info(f"  初始資金: {m['initial_capital']:>12,.0f} TWD")
        logger.info(f"  最終資產: {m['final_equity']:>12,.0f} TWD")
        logger.info(f"  總報酬率: {m['total_return']:>11.2%}")
        logger.info(f"  年化報酬: {m['annual_return']:>11.2%}")
        logger.info(f"  夏普比率: {m['sharpe_ratio']:>11.4f}")
        logger.info(f"  最大回撤: {m['max_drawdown']:>11.2%}")
        logger.info(f"  Calmar 比: {m['calmar_ratio']:>10.4f}")
        logger.info(f"  勝率:     {m['win_rate']:>11.2%}")
        logger.info(f"  平均獲利: {m['avg_win_pct']:>11.2%}")
        logger.info(f"  平均虧損: {m['avg_loss_pct']:>11.2%}")
        logger.info(f"  獲利因子: {m['profit_factor']:>11.4f}")
        logger.info(f"  總交易數: {m['total_trades']:>11d}")
        logger.info(f"  平均持倉: {m['avg_holding_days']:>11.1f} 天")
        logger.info("=" * 50)


# ─── 績效摘要輔助 ─────────────────────────────────────────────

def format_metrics_table(metrics: dict) -> str:
    """輸出績效摘要表格（純文字）"""
    lines = [
        "=" * 50,
        "台股預測回測績效報告",
        "=" * 50,
        f"{'指標':<20}{'數值':>20}",
        "-" * 40,
        f"{'初始資金':<20}{metrics['initial_capital']:>18,.0f}",
        f"{'最終資產':<20}{metrics['final_equity']:>18,.0f}",
        f"{'總報酬率':<20}{metrics['total_return']:>18.2%}",
        f"{'年化報酬':<20}{metrics['annual_return']:>18.2%}",
        f"{'夏普比率':<20}{metrics['sharpe_ratio']:>18.4f}",
        f"{'最大回撤':<20}{metrics['max_drawdown']:>18.2%}",
        f"{'Calmar Ratio':<20}{metrics['calmar_ratio']:>18.4f}",
        f"{'勝率':<20}{metrics['win_rate']:>18.2%}",
        f"{'獲利因子':<20}{metrics['profit_factor']:>18.4f}",
        f"{'總交易筆數':<18}{metrics['total_trades']:>20d}",
        "=" * 50,
    ]
    return "\n".join(lines)
