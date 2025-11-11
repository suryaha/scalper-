"""
Backtesting Engine
Simulates trading based on historical data and strategy signals
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime
from strategy import Signal, VWAPHMAStrategy


class Trade:
    """Represents a single trade"""

    def __init__(self, entry_time, entry_price, quantity=1):
        self.entry_time = entry_time
        self.entry_price = entry_price
        self.quantity = quantity
        self.exit_time = None
        self.exit_price = None
        self.stop_loss = None
        self.take_profit = None
        self.pnl = 0
        self.pnl_percent = 0
        self.status = 'open'  # open, closed, stopped_out

    def close_trade(self, exit_time, exit_price, reason='signal'):
        """Close the trade"""
        self.exit_time = exit_time
        self.exit_price = exit_price
        self.pnl = (exit_price - self.entry_price) * self.quantity
        self.pnl_percent = ((exit_price - self.entry_price) / self.entry_price) * 100
        self.status = reason

    def __repr__(self):
        return (f"Trade(entry={self.entry_price:.2f}@{self.entry_time}, "
                f"exit={self.exit_price:.2f if self.exit_price else 'Open'}@{self.exit_time}, "
                f"PnL={self.pnl:.2f} ({self.pnl_percent:.2f}%))")


class Backtester:
    """
    Backtesting engine for trading strategies
    """

    def __init__(self, initial_capital: float = 100000, position_size: float = 0.1,
                 commission: float = 0.0003, slippage: float = 0.0001):
        """
        Initialize backtester

        Args:
            initial_capital: Starting capital
            position_size: Position size as fraction of capital (0.1 = 10%)
            commission: Commission per trade as decimal (0.0003 = 0.03%)
            slippage: Slippage per trade as decimal (0.0001 = 0.01%)
        """
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.position_size = position_size
        self.commission = commission
        self.slippage = slippage

        self.trades: List[Trade] = []
        self.open_trade: Optional[Trade] = None
        self.equity_curve = []
        self.results = None

    def calculate_position_quantity(self, price: float) -> int:
        """
        Calculate position quantity based on available capital

        Args:
            price: Entry price

        Returns:
            Quantity to trade
        """
        position_value = self.capital * self.position_size
        quantity = int(position_value / price)
        return max(1, quantity)  # At least 1 unit

    def apply_costs(self, price: float, is_buy: bool) -> float:
        """
        Apply commission and slippage to price

        Args:
            price: Original price
            is_buy: True if buying, False if selling

        Returns:
            Adjusted price
        """
        # Add slippage
        if is_buy:
            price = price * (1 + self.slippage)
        else:
            price = price * (1 - self.slippage)

        return price

    def check_stop_loss_take_profit(self, row: pd.Series) -> bool:
        """
        Check if stop loss or take profit is hit

        Args:
            row: Current bar data

        Returns:
            True if position should be closed
        """
        if not self.open_trade:
            return False

        # Check stop loss
        if self.open_trade.stop_loss and row['low'] <= self.open_trade.stop_loss:
            exit_price = self.apply_costs(self.open_trade.stop_loss, False)
            self.open_trade.close_trade(row['datetime'], exit_price, 'stopped_out')
            self.trades.append(self.open_trade)

            # Update capital
            commission_cost = exit_price * self.open_trade.quantity * self.commission
            self.capital += self.open_trade.pnl - commission_cost
            self.open_trade = None
            return True

        # Check take profit
        if self.open_trade.take_profit and row['high'] >= self.open_trade.take_profit:
            exit_price = self.apply_costs(self.open_trade.take_profit, False)
            self.open_trade.close_trade(row['datetime'], exit_price, 'take_profit')
            self.trades.append(self.open_trade)

            # Update capital
            commission_cost = exit_price * self.open_trade.quantity * self.commission
            self.capital += self.open_trade.pnl - commission_cost
            self.open_trade = None
            return True

        return False

    def run(self, df: pd.DataFrame, strategy: VWAPHMAStrategy) -> Dict:
        """
        Run backtest on data

        Args:
            df: DataFrame with signals
            strategy: Trading strategy instance

        Returns:
            Dictionary with backtest results
        """
        # Generate signals
        df = strategy.generate_signals(df)

        self.equity_curve = [self.initial_capital]

        for idx, row in df.iterrows():
            # Check stop loss and take profit first
            self.check_stop_loss_take_profit(row)

            signal = strategy.get_signal(row)

            # Entry logic
            if signal == Signal.BUY and self.open_trade is None:
                entry_price = self.apply_costs(row['close'], True)
                quantity = self.calculate_position_quantity(entry_price)

                # Deduct commission
                commission_cost = entry_price * quantity * self.commission
                self.capital -= commission_cost

                # Open trade
                self.open_trade = Trade(row['datetime'], entry_price, quantity)
                self.open_trade.stop_loss = strategy.get_stop_loss(row, entry_price)
                self.open_trade.take_profit = strategy.get_take_profit(row, entry_price)

            # Exit logic
            elif signal == Signal.SELL and self.open_trade is not None:
                exit_price = self.apply_costs(row['close'], False)
                self.open_trade.close_trade(row['datetime'], exit_price, 'closed')
                self.trades.append(self.open_trade)

                # Update capital
                commission_cost = exit_price * self.open_trade.quantity * self.commission
                self.capital += self.open_trade.pnl - commission_cost
                self.open_trade = None

            # Update equity curve
            current_equity = self.capital
            if self.open_trade:
                unrealized_pnl = (row['close'] - self.open_trade.entry_price) * self.open_trade.quantity
                current_equity += unrealized_pnl

            self.equity_curve.append(current_equity)

        # Close any open trade at the end
        if self.open_trade:
            last_row = df.iloc[-1]
            exit_price = self.apply_costs(last_row['close'], False)
            self.open_trade.close_trade(last_row['datetime'], exit_price, 'eod_close')
            self.trades.append(self.open_trade)

            commission_cost = exit_price * self.open_trade.quantity * self.commission
            self.capital += self.open_trade.pnl - commission_cost
            self.open_trade = None

        # Calculate metrics
        self.results = self.calculate_metrics(df)
        return self.results

    def calculate_metrics(self, df: pd.DataFrame) -> Dict:
        """
        Calculate performance metrics

        Args:
            df: DataFrame with trading data

        Returns:
            Dictionary with metrics
        """
        if not self.trades:
            return {
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'win_rate': 0,
                'total_pnl': 0,
                'total_return': 0,
                'avg_win': 0,
                'avg_loss': 0,
                'profit_factor': 0,
                'max_drawdown': 0,
                'sharpe_ratio': 0,
                'final_capital': self.capital
            }

        trades_df = pd.DataFrame([{
            'entry_time': t.entry_time,
            'entry_price': t.entry_price,
            'exit_time': t.exit_time,
            'exit_price': t.exit_price,
            'pnl': t.pnl,
            'pnl_percent': t.pnl_percent,
            'status': t.status
        } for t in self.trades])

        winning_trades = trades_df[trades_df['pnl'] > 0]
        losing_trades = trades_df[trades_df['pnl'] < 0]

        total_wins = winning_trades['pnl'].sum() if len(winning_trades) > 0 else 0
        total_losses = abs(losing_trades['pnl'].sum()) if len(losing_trades) > 0 else 0

        # Calculate max drawdown
        equity_series = pd.Series(self.equity_curve)
        cummax = equity_series.cummax()
        drawdown = (equity_series - cummax) / cummax * 100
        max_drawdown = drawdown.min()

        # Calculate Sharpe ratio (simplified)
        returns = equity_series.pct_change().dropna()
        sharpe_ratio = (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() != 0 else 0

        return {
            'total_trades': len(self.trades),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': len(winning_trades) / len(self.trades) * 100,
            'total_pnl': self.capital - self.initial_capital,
            'total_return': (self.capital - self.initial_capital) / self.initial_capital * 100,
            'avg_win': winning_trades['pnl'].mean() if len(winning_trades) > 0 else 0,
            'avg_loss': losing_trades['pnl'].mean() if len(losing_trades) > 0 else 0,
            'profit_factor': total_wins / total_losses if total_losses > 0 else float('inf'),
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'final_capital': self.capital,
            'avg_trade_duration': self._calculate_avg_duration(trades_df)
        }

    def _calculate_avg_duration(self, trades_df: pd.DataFrame) -> str:
        """Calculate average trade duration"""
        if len(trades_df) == 0:
            return "N/A"

        durations = (trades_df['exit_time'] - trades_df['entry_time']).mean()
        return str(durations)

    def get_trades_dataframe(self) -> pd.DataFrame:
        """
        Get all trades as DataFrame

        Returns:
            DataFrame with all trades
        """
        if not self.trades:
            return pd.DataFrame()

        return pd.DataFrame([{
            'entry_time': t.entry_time,
            'entry_price': t.entry_price,
            'exit_time': t.exit_time,
            'exit_price': t.exit_price,
            'quantity': t.quantity,
            'pnl': t.pnl,
            'pnl_percent': t.pnl_percent,
            'status': t.status
        } for t in self.trades])
