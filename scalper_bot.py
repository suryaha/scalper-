"""
VWAP Crossover Scalping Bot
Strategy: Buy on dips after VWAP crossover, target 3-5 points
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Position:
    """Single position"""
    entry_time: datetime
    entry_price: float
    quantity: int
    target_price: float

    def get_pnl(self, current_price: float) -> float:
        return (current_price - self.entry_price) * self.quantity


class ScalperBot:
    """
    VWAP Crossover Scalping Bot
    - Enters after price crosses above VWAP
    - Buys on every dip/pullback
    - Exits at 3-5 point target
    """

    def __init__(self,
                 target_points: float = 4.0,  # Target profit in points
                 max_positions: int = 3,      # Max pyramiding positions
                 dip_threshold: float = 0.5,  # Minimum dip % to buy
                 position_size: int = 1):     # Lots per entry

        self.target_points = target_points
        self.max_positions = max_positions
        self.dip_threshold = dip_threshold
        self.position_size = position_size

        # State tracking
        self.positions: List[Position] = []
        self.bullish_mode = False
        self.last_peak = 0
        self.trades_history = []

        # Performance tracking
        self.total_pnl = 0
        self.winning_trades = 0
        self.losing_trades = 0

    def check_vwap_crossover(self, current_row: pd.Series, prev_row: pd.Series) -> bool:
        """
        Check if price crossed above VWAP (bullish signal)

        Args:
            current_row: Current candle data
            prev_row: Previous candle data

        Returns:
            True if bullish crossover detected
        """
        # Price was below VWAP, now above
        if prev_row['close'] <= prev_row['vwap'] and current_row['close'] > current_row['vwap']:
            return True
        return False

    def check_trend_5min(self, df_5min: pd.DataFrame, current_time: int) -> bool:
        """
        Check 5-min trend using HMA

        Args:
            df_5min: 5-minute timeframe data
            current_time: Current timestamp

        Returns:
            True if uptrend confirmed
        """
        # Get latest 5-min candle
        recent_5min = df_5min[df_5min['time'] <= current_time].tail(3)

        if len(recent_5min) < 2:
            return False

        # Check if HMA is trending up
        hma_trend = recent_5min['hma'].diff().iloc[-1] > 0

        # Check if price above VWAP on 5-min
        price_above_vwap = recent_5min['close'].iloc[-1] > recent_5min['vwap'].iloc[-1]

        return hma_trend and price_above_vwap

    def detect_dip(self, current_row: pd.Series) -> bool:
        """
        Detect if current price is a dip (pullback from peak)

        Args:
            current_row: Current candle data

        Returns:
            True if dip detected
        """
        current_price = current_row['close']

        # Update peak
        if current_price > self.last_peak:
            self.last_peak = current_price
            return False

        # Check if price dropped from peak
        if self.last_peak > 0:
            drop_pct = ((self.last_peak - current_price) / self.last_peak) * 100

            # Price dropped enough to be considered a dip
            if drop_pct >= self.dip_threshold:
                # Additional checks: price should be above lower band and HMA
                above_lower_band = current_price > current_row['lower_band']
                above_hma = current_price > current_row['hma']

                return above_lower_band and above_hma

        return False

    def should_enter(self, current_row: pd.Series, df_5min: pd.DataFrame) -> bool:
        """
        Determine if bot should enter position

        Args:
            current_row: Current 1-min candle
            df_5min: 5-min timeframe data

        Returns:
            True if should enter
        """
        # Check max positions limit
        if len(self.positions) >= self.max_positions:
            return False

        # Must be in bullish mode (after VWAP crossover)
        if not self.bullish_mode:
            return False

        # Check 5-min trend confirmation
        if not self.check_trend_5min(df_5min, current_row['time']):
            return False

        # Check for dip
        if self.detect_dip(current_row):
            return True

        return False

    def enter_position(self, current_row: pd.Series):
        """
        Enter a new position

        Args:
            current_row: Current candle data
        """
        entry_price = current_row['close']
        target_price = entry_price + self.target_points

        position = Position(
            entry_time=current_row['datetime'],
            entry_price=entry_price,
            quantity=self.position_size,
            target_price=target_price
        )

        self.positions.append(position)
        print(f"✅ ENTRY: {current_row['datetime']} | Price: {entry_price:.2f} | Target: {target_price:.2f} | Positions: {len(self.positions)}")

    def check_exit(self, current_row: pd.Series) -> bool:
        """
        Check if should exit all positions

        Args:
            current_row: Current candle data

        Returns:
            True if exited
        """
        if not self.positions:
            return False

        current_price = current_row['close']

        # Calculate average entry and total PnL
        avg_entry = sum(p.entry_price for p in self.positions) / len(self.positions)
        total_pnl_points = current_price - avg_entry

        # Exit if target reached
        if total_pnl_points >= self.target_points:
            self.exit_all_positions(current_row, "TARGET_HIT")
            return True

        # Exit if price drops below HMA and VWAP (trend reversal)
        if current_price < current_row['hma'] and current_price < current_row['vwap']:
            self.exit_all_positions(current_row, "TREND_REVERSAL")
            return True

        # Exit if price hits lower band (support broken)
        if current_price <= current_row['lower_band']:
            self.exit_all_positions(current_row, "SUPPORT_BROKEN")
            return True

        return False

    def exit_all_positions(self, current_row: pd.Series, reason: str):
        """
        Exit all open positions

        Args:
            current_row: Current candle data
            reason: Exit reason
        """
        exit_price = current_row['close']
        total_pnl = 0

        for pos in self.positions:
            pnl = pos.get_pnl(exit_price)
            total_pnl += pnl

            # Record trade
            self.trades_history.append({
                'entry_time': pos.entry_time,
                'entry_price': pos.entry_price,
                'exit_time': current_row['datetime'],
                'exit_price': exit_price,
                'pnl': pnl,
                'pnl_points': exit_price - pos.entry_price,
                'reason': reason
            })

        # Update stats
        self.total_pnl += total_pnl
        if total_pnl > 0:
            self.winning_trades += 1
        else:
            self.losing_trades += 1

        print(f"🔴 EXIT: {current_row['datetime']} | Price: {exit_price:.2f} | PnL: {total_pnl:.2f} | Reason: {reason}")

        # Clear positions
        self.positions.clear()
        self.bullish_mode = False  # Reset bullish mode after exit
        self.last_peak = 0

    def run(self, df_1min: pd.DataFrame, df_5min: pd.DataFrame) -> Dict:
        """
        Run the trading bot

        Args:
            df_1min: 1-minute timeframe data
            df_5min: 5-minute timeframe data

        Returns:
            Trading results and statistics
        """
        print("🤖 Starting Scalper Bot...")
        print(f"📊 Data: {len(df_1min)} candles (1-min) | {len(df_5min)} candles (5-min)")
        print(f"🎯 Target: {self.target_points} points | Max Positions: {self.max_positions}\n")

        prev_row = None

        for idx, row in df_1min.iterrows():

            # Check for VWAP crossover (bullish signal)
            if prev_row is not None and not self.bullish_mode:
                if self.check_vwap_crossover(row, prev_row):
                    self.bullish_mode = True
                    self.last_peak = row['close']
                    print(f"🟢 BULLISH MODE ACTIVATED: {row['datetime']} | Price crossed VWAP at {row['close']:.2f}")

            # Check exit conditions first
            if self.positions:
                self.check_exit(row)

            # Check entry conditions
            if self.should_enter(row, df_5min):
                self.enter_position(row)

            prev_row = row

        # Close any remaining positions
        if self.positions and prev_row is not None:
            self.exit_all_positions(prev_row, "EOD")

        # Generate results
        return self.generate_results()

    def generate_results(self) -> Dict:
        """Generate trading results and statistics"""

        total_trades = len(self.trades_history)

        if total_trades == 0:
            return {
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'win_rate': 0,
                'total_pnl': 0,
                'avg_win': 0,
                'avg_loss': 0,
                'profit_factor': 0
            }

        trades_df = pd.DataFrame(self.trades_history)

        winning = trades_df[trades_df['pnl'] > 0]
        losing = trades_df[trades_df['pnl'] <= 0]

        total_wins = winning['pnl'].sum() if len(winning) > 0 else 0
        total_losses = abs(losing['pnl'].sum()) if len(losing) > 0 else 0

        results = {
            'total_trades': total_trades,
            'winning_trades': len(winning),
            'losing_trades': len(losing),
            'win_rate': (len(winning) / total_trades * 100) if total_trades > 0 else 0,
            'total_pnl': self.total_pnl,
            'avg_win': winning['pnl'].mean() if len(winning) > 0 else 0,
            'avg_loss': losing['pnl'].mean() if len(losing) > 0 else 0,
            'profit_factor': (total_wins / total_losses) if total_losses > 0 else float('inf'),
            'trades_df': trades_df
        }

        return results
