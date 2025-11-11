"""
Risk Management Module
Handles position sizing, risk limits, and trade validation
"""

from typing import Dict, Optional
import pandas as pd


class RiskManager:
    """
    Manages risk parameters and validates trades
    """

    def __init__(self,
                 max_risk_per_trade: float = 0.02,
                 max_daily_loss: float = 0.05,
                 max_positions: int = 1,
                 max_drawdown: float = 0.15):
        """
        Initialize risk manager

        Args:
            max_risk_per_trade: Maximum risk per trade as fraction (0.02 = 2%)
            max_daily_loss: Maximum daily loss as fraction (0.05 = 5%)
            max_positions: Maximum concurrent positions
            max_drawdown: Maximum drawdown before stopping (0.15 = 15%)
        """
        self.max_risk_per_trade = max_risk_per_trade
        self.max_daily_loss = max_daily_loss
        self.max_positions = max_positions
        self.max_drawdown = max_drawdown

        self.daily_pnl = 0
        self.starting_capital = 0
        self.peak_capital = 0
        self.open_positions = 0

    def reset_daily(self, current_capital: float):
        """
        Reset daily tracking

        Args:
            current_capital: Current capital
        """
        self.daily_pnl = 0
        self.starting_capital = current_capital
        if current_capital > self.peak_capital:
            self.peak_capital = current_capital

    def can_open_position(self, current_capital: float) -> tuple[bool, str]:
        """
        Check if new position can be opened

        Args:
            current_capital: Current account capital

        Returns:
            Tuple of (can_trade, reason)
        """
        # Check max positions
        if self.open_positions >= self.max_positions:
            return False, "Maximum positions reached"

        # Check daily loss limit
        if self.starting_capital > 0:
            daily_loss_pct = (current_capital - self.starting_capital) / self.starting_capital
            if daily_loss_pct < -self.max_daily_loss:
                return False, f"Daily loss limit reached ({daily_loss_pct*100:.2f}%)"

        # Check max drawdown
        if self.peak_capital > 0:
            drawdown = (self.peak_capital - current_capital) / self.peak_capital
            if drawdown > self.max_drawdown:
                return False, f"Maximum drawdown exceeded ({drawdown*100:.2f}%)"

        return True, "OK"

    def calculate_position_size(self,
                                capital: float,
                                entry_price: float,
                                stop_loss: float,
                                max_position_pct: float = 0.1) -> int:
        """
        Calculate position size based on risk

        Args:
            capital: Available capital
            entry_price: Entry price
            stop_loss: Stop loss price
            max_position_pct: Max position size as % of capital

        Returns:
            Position quantity
        """
        # Calculate risk per share
        risk_per_share = abs(entry_price - stop_loss)

        if risk_per_share == 0:
            # Fallback to percentage-based sizing
            position_value = capital * max_position_pct
            quantity = int(position_value / entry_price)
            return max(1, quantity)

        # Calculate position size based on risk
        max_risk_amount = capital * self.max_risk_per_trade
        quantity = int(max_risk_amount / risk_per_share)

        # Apply max position size limit
        max_quantity = int((capital * max_position_pct) / entry_price)
        quantity = min(quantity, max_quantity)

        return max(1, quantity)

    def update_position(self, opened: bool = False, closed: bool = False):
        """
        Update position count

        Args:
            opened: True if position opened
            closed: True if position closed
        """
        if opened:
            self.open_positions += 1
        if closed:
            self.open_positions = max(0, self.open_positions - 1)

    def update_daily_pnl(self, pnl: float):
        """
        Update daily P&L

        Args:
            pnl: Trade P&L
        """
        self.daily_pnl += pnl

    def get_risk_metrics(self, current_capital: float) -> Dict:
        """
        Get current risk metrics

        Args:
            current_capital: Current capital

        Returns:
            Dictionary with risk metrics
        """
        daily_return = 0
        if self.starting_capital > 0:
            daily_return = (current_capital - self.starting_capital) / self.starting_capital * 100

        drawdown = 0
        if self.peak_capital > 0:
            drawdown = (self.peak_capital - current_capital) / self.peak_capital * 100

        return {
            'open_positions': self.open_positions,
            'daily_pnl': self.daily_pnl,
            'daily_return': daily_return,
            'current_drawdown': drawdown,
            'peak_capital': self.peak_capital,
            'risk_remaining': max(0, self.max_daily_loss * 100 + daily_return)
        }

    def validate_trade(self,
                      entry_price: float,
                      stop_loss: float,
                      take_profit: float) -> tuple[bool, str]:
        """
        Validate trade parameters

        Args:
            entry_price: Entry price
            stop_loss: Stop loss price
            take_profit: Take profit price

        Returns:
            Tuple of (is_valid, reason)
        """
        # Check if stop loss is valid
        if stop_loss >= entry_price:
            return False, "Stop loss must be below entry price"

        # Check if take profit is valid
        if take_profit <= entry_price:
            return False, "Take profit must be above entry price"

        # Check risk-reward ratio (minimum 1:1.5)
        risk = entry_price - stop_loss
        reward = take_profit - entry_price
        risk_reward = reward / risk if risk > 0 else 0

        if risk_reward < 1.5:
            return False, f"Risk-reward ratio too low ({risk_reward:.2f})"

        return True, "OK"
