
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


class CalculateFactors:
    def __init__(self, start_date=None, end_date=None):
        self.start_date = start_date
        self.end_date = end_date
        self.factor_names = {
            'CORR_FACTOR_NAMES': {
            'corr_price_turn_1M': 'Turnover rate vs. price (same day)',
            'corr_price_turn_post_1M': 'Turnover rate vs. price (turnover leads by one day)',
            'corr_price_turn_prior_1M': 'Turnover rate vs. price (price or return leads by one day)',
            'corr_ret_turn_1M': 'Turnover rate vs. return (same day)',
            'corr_ret_turn_post_1M': 'Turnover rate vs. return (turnover leads by one day)',
            'corr_ret_turn_prior_1M': 'Turnover rate vs. return (price or return leads by one day)',
            'corr_ret_turnd_1M': 'Change in turnover rate vs. return (same day)',
            'corr_ret_turnd_post_1M': 'Change in turnover rate vs. return (turnover leads by one day)',
            'corr_ret_turnd_prior_1M': 'Change in turnover rate vs. return (price or return leads by one day)',
            }
        }
        self._get_data()

    def _get_data(self):
        BASE_DIR = Path(__file__).resolve().parent
        DATA_PATH = BASE_DIR / "sp500_data" / "sp500_processed_data.pq"
        self.cleaned_data = pd.read_parquet(DATA_PATH)

    def calculate_corr_factors(self, window=20):

        factor_names = self.factor_names["CORR_FACTOR_NAMES"]

        # 1. Prepare data
        cols = [
            "permno", "ticker", "dlycaldt",
            "turnover", "adj_close", "dlyretx",
            "ohlcv_missing_flag"
        ]

        df = self.cleaned_data[cols].copy()
        df["dlycaldt"] = pd.to_datetime(df["dlycaldt"])

        df = df.sort_values(["permno", "dlycaldt"])

        # Ensure one observation per security-date
        if df.duplicated(["permno", "dlycaldt"]).any():
            raise ValueError("Duplicate PERMNO-date observations found.")

        # 2. Construct common trading calendar
        calendar = pd.DatetimeIndex(
            df["dlycaldt"].dropna().unique()
        ).sort_values()

        all_factors = []

        # 3. Rolling correlation helper
        def rolling_corr(x, y):
            return x.rolling(
                window=window,
                min_periods=window
            ).corr(y)

        # 4. Calculate each stock separately
        for permno, group in df.groupby("permno", sort=False):

            group = group.set_index("dlycaldt")

            # Preserve missing trading days
            stock_calendar = calendar[
                (calendar >= group.index.min())
                & (calendar <= group.index.max())
                ]
            group = group.reindex(stock_calendar)

            # Mask invalid market observations
            valid = (
                    group["ohlcv_missing_flag"].eq(0)
                    & group["turnover"].notna()
                    & group["adj_close"].notna()
                    & group["dlyretx"].notna()
            )

            turn = group["turnover"].where(valid)
            price = group["adj_close"].where(valid)
            ret = group["dlyretx"].where(valid)

            # Daily change in turnover
            turn_change = turn.diff()

            # 5. Calculate all nine factors
            factors = {
                "corr_price_turn_1M":
                    rolling_corr(turn, price),

                "corr_price_turn_post_1M":
                    rolling_corr(turn.shift(1), price),

                "corr_price_turn_prior_1M":
                    rolling_corr(turn, price.shift(1)),

                "corr_ret_turn_1M":
                    rolling_corr(turn, ret),

                "corr_ret_turn_post_1M":
                    rolling_corr(turn.shift(1), ret),

                "corr_ret_turn_prior_1M":
                    rolling_corr(turn, ret.shift(1)),

                "corr_ret_turnd_1M":
                    rolling_corr(turn_change, ret),

                "corr_ret_turnd_post_1M":
                    rolling_corr(turn_change.shift(1), ret),

                "corr_ret_turnd_prior_1M":
                    rolling_corr(turn_change, ret.shift(1))
            }

            # 6. Combine stock-level factors
            factor_df = pd.DataFrame(factors, index=group.index)

            # Do not publish a factor for an invalid current day
            factor_df = factor_df.where(valid, axis=0)

            factor_df["equity"] = group["ticker"]
            factor_df.index.name = "date"

            # 7. Filter output dates AFTER rolling calculation
            if self.start_date is not None:
                factor_df = factor_df.loc[
                    factor_df.index >= pd.Timestamp(self.start_date)
                    ]

            if self.end_date is not None:
                factor_df = factor_df.loc[
                    factor_df.index <= pd.Timestamp(self.end_date)
                    ]

            # 8. Convert wide format to long format
            long_df = factor_df.reset_index().melt(
                id_vars=["date", "equity"],
                value_vars=list(factor_names.keys()),
                var_name="factor_code",
                value_name="factor_value"
            )

            # Remove unavailable factor values
            long_df = long_df.dropna(
                subset=["equity", "factor_value"]
            )

            # Map factor codes to factor names
            long_df["factor_name"] = (
                long_df["factor_code"].map(factor_names)
            )

            all_factors.append(
                long_df[
                    ["date", "factor_name", "equity", "factor_value"]
                ]
            )

        # 9. Concatenate all securities
        result = pd.concat(all_factors, ignore_index=True)

        result = result.sort_values(
            ["date", "equity", "factor_name"]
        ).reset_index(drop=True)

        return result
