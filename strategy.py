"""
Trading Strategy Module
Implements VWAP Band + HMA based trading strategy
"""

import pandas as pd
import numpy as np
from enum import Enum


class Signal(Enum):
    """Trading signals"""
    BUY = 1
    SELL = -1
    HOLD = 0


class VWAPHMAStrategy:
    """
    Trading strategy based on VWAP Bands and Hull Moving Average

    Strategy Rules:
    - BUY: Price touches/crosses lower VWAP band AND close > HMA (bullish)
    - SELL: Price touches/crosses upper VWAP band OR close < HMA (bearish)
    - Additional confirmation from HMA trend
    """

    def __init__(self, aggressive: bool = False):
        """
        Initialize strategy

        Args:
            aggressive: If True, uses more aggressive entry/exit rules
        """
        self.aggressive = aggressive
        self.signals = None

    def calculate_hma_trend(self, df: pd.DataFrame, period: int = 3) -> pd.Series:
        """
        Calculate HMA trend direction

        Args:
            df: DataFrame with HMA values
            period: Period for trend calculation

        Returns:
            Series with trend values (1=up, -1=down, 0=neutral)
        """
        hma_diff = df['hma'].diff(period)
        trend = pd.Series(0, index=df.index)
        trend[hma_diff > 0] = 1
        trend[hma_diff < 0] = -1
        return trend

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trading signals based on strategy rules

        Args:
            df: DataFrame with OHLC, VWAP, bands, and HMA

        Returns:
            DataFrame with added signal columns
        """
        df = df.copy()

        # Calculate HMA trend
        df['hma_trend'] = self.calculate_hma_trend(df)

        # Calculate distance from VWAP bands (normalized)
        df['dist_lower_band'] = (df['close'] - df['lower_band']) / df['close'] * 100
        df['dist_upper_band'] = (df['upper_band'] - df['close']) / df['close'] * 100

        # Calculate price position relative to HMA
        df['price_vs_hma'] = df['close'] - df['hma']
        df['price_above_hma'] = df['price_vs_hma'] > 0

        # Initialize signal column
        df['signal'] = Signal.HOLD.value

        # BUY Signal Conditions
        if self.aggressive:
            # Aggressive: Enter when price is near lower band
            buy_condition = (
                (df['dist_lower_band'] <= 1.0) &  # Close to lower band
                (df['close'] > df['hma']) &  # Price above HMA
                (df['hma_trend'] >= 0)  # HMA trending up or neutral
            )
        else:
            # Conservative: Enter only when strong conditions
            buy_condition = (
                (df['dist_lower_band'] <= 0.5) &  # Very close to lower band
                (df['close'] > df['hma']) &  # Price above HMA
                (df['hma_trend'] == 1) &  # HMA trending up
                (df['low'] <= df['lower_band'])  # Actually touched lower band
            )

        df.loc[buy_condition, 'signal'] = Signal.BUY.value

        # SELL Signal Conditions
        if self.aggressive:
            # Aggressive: Exit when price near upper band or below HMA
            sell_condition = (
                (df['dist_upper_band'] <= 1.0) |  # Close to upper band
                (df['close'] < df['hma']) |  # Price below HMA
                (df['hma_trend'] == -1)  # HMA trending down
            )
        else:
            # Conservative: Exit only on strong signals
            sell_condition = (
                (df['dist_upper_band'] <= 0.5) |  # Very close to upper band
                (df['high'] >= df['upper_band']) |  # Touched upper band
                ((df['close'] < df['hma']) & (df['hma_trend'] == -1))  # Price below HMA and trending down
            )

        df.loc[sell_condition, 'signal'] = Signal.SELL.value

        # Additional features for analysis
        df['vwap_position'] = np.where(
            df['close'] > df['vwap'], 1,
            np.where(df['close'] < df['vwap'], -1, 0)
        )

        self.signals = df
        return df

    def get_signal(self, row: pd.Series) -> Signal:
        """
        Get trading signal for a single row

        Args:
            row: Single row from DataFrame

        Returns:
            Signal enum
        """
        if row['signal'] == Signal.BUY.value:
            return Signal.BUY
        elif row['signal'] == Signal.SELL.value:
            return Signal.SELL
        else:
            return Signal.HOLD

    def get_entry_price(self, row: pd.Series) -> float:
        """
        Get recommended entry price

        Args:
            row: Single row from DataFrame

        Returns:
            Entry price
        """
        # For buy signals, enter at close or slightly above
        if row['signal'] == Signal.BUY.value:
            return row['close']
        return None

    def get_stop_loss(self, row: pd.Series, entry_price: float) -> float:
        """
        Calculate stop loss price

        Args:
            row: Single row from DataFrame
            entry_price: Entry price

        Returns:
            Stop loss price
        """
        # Stop loss below lower VWAP band
        return row['lower_band'] * 0.99

    def get_take_profit(self, row: pd.Series, entry_price: float) -> float:
        """
        Calculate take profit price

        Args:
            row: Single row from DataFrame
            entry_price: Entry price

        Returns:
            Take profit price
        """
        # Take profit at upper VWAP band
        return row['upper_band'] * 0.99
