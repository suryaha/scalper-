"""
Data Loader Module
Handles loading and processing CSV data with OHLC, VWAP, VWAP Bands, and HMA
"""

import pandas as pd
from datetime import datetime
from typing import Optional


class DataLoader:
    """Load and preprocess trading data from CSV files"""

    def __init__(self, filepath: str):
        """
        Initialize data loader

        Args:
            filepath: Path to CSV file
        """
        self.filepath = filepath
        self.data = None

    def load_data(self) -> pd.DataFrame:
        """
        Load CSV data and preprocess

        Returns:
            DataFrame with processed data
        """
        # Load CSV
        self.data = pd.read_csv(self.filepath)

        # Convert timestamp to datetime
        self.data['datetime'] = pd.to_datetime(self.data['time'], unit='s')

        # Rename columns for clarity
        self.data.rename(columns={
            'Upper Band #1': 'upper_band',
            'Lower Band #1': 'lower_band'
        }, inplace=True)

        # Convert column names to lowercase
        self.data.columns = [col.lower() if col not in ['upper_band', 'lower_band', 'HMA'] else col for col in self.data.columns]
        self.data.rename(columns={'HMA': 'hma', 'VWAP': 'vwap'}, inplace=True)

        # Sort by time
        self.data.sort_values('time', inplace=True)
        self.data.reset_index(drop=True, inplace=True)

        return self.data

    def get_data(self) -> pd.DataFrame:
        """
        Get loaded data

        Returns:
            DataFrame with data
        """
        if self.data is None:
            self.load_data()
        return self.data

    def get_data_range(self, start_time: Optional[datetime] = None,
                       end_time: Optional[datetime] = None) -> pd.DataFrame:
        """
        Get data within a specific time range

        Args:
            start_time: Start datetime
            end_time: End datetime

        Returns:
            Filtered DataFrame
        """
        if self.data is None:
            self.load_data()

        df = self.data.copy()

        if start_time:
            df = df[df['datetime'] >= start_time]
        if end_time:
            df = df[df['datetime'] <= end_time]

        return df

    def get_summary(self) -> dict:
        """
        Get summary statistics of the data

        Returns:
            Dictionary with summary stats
        """
        if self.data is None:
            self.load_data()

        return {
            'total_rows': len(self.data),
            'start_time': self.data['datetime'].min(),
            'end_time': self.data['datetime'].max(),
            'price_range': {
                'min': self.data['low'].min(),
                'max': self.data['high'].max(),
                'avg_close': self.data['close'].mean()
            },
            'vwap_avg': self.data['vwap'].mean(),
            'hma_avg': self.data['hma'].mean()
        }
