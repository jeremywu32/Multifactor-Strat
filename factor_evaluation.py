from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


class FactorEvaluation:
    def __init__(self, factors):
        self.factors = factors
        self._get_data()
        self._resample_trading_days()
        self._resample_returns()
        self._resample_factors()


    def _get_data(self):
        BASE_DIR = Path(__file__).resolve().parent
        DATA_PATH = BASE_DIR / "sp500_data" / "sp500_processed_data.pq"
        self.cleaned_data = pd.read_parquet(DATA_PATH)


    def _resample_trading_days(self):
        df = self.cleaned_data.copy()

        # Convert to datetime
        df["date"] = pd.to_datetime(df["dlycaldt"]).dt.normalize()

        # Get observed market trading dates
        trade_dates = (
            df.loc[df["dlyvol"] > 0, ["date"]]
            .drop_duplicates()
            .sort_values("date")
            .reset_index(drop=True)
        )

        # Assign week and month
        trade_dates["week"] = trade_dates["date"].dt.to_period("W-FRI")
        trade_dates["month"] = trade_dates["date"].dt.to_period("M")

        # Last actual trading date of each week
        self.weekly_dates = (
            trade_dates.groupby("week", as_index=False)["date"]
            .max()
        )

        # Last actual trading date of each month
        self.monthly_dates = (
            trade_dates.groupby("month", as_index=False)["date"]
            .max()
        )

    def _resample_factors(self):
        """
        Extract weekly and monthly factor observations.

        Input columns:
            date, factor_name, equity, factor_value
        """

        df = self.factors.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()

        # Weekly factor observations
        self.weekly_factors = (
            df[df["date"].isin(self.weekly_dates["date"])]
            .dropna(subset=["factor_value"])
            .sort_values(["date", "factor_name", "equity"])
            .reset_index(drop=True)
        )

        # Monthly factor observations
        self.monthly_factors = (
            df[df["date"].isin(self.monthly_dates["date"])]
            .dropna(subset=["factor_value"])
            .sort_values(["date", "factor_name", "equity"])
            .reset_index(drop=True)
        )

        # Keep the original four-column format
        columns = ["date", "factor_name", "equity", "factor_value"]

        self.weekly_factors = self.weekly_factors[columns]
        self.monthly_factors = self.monthly_factors[columns]

    def _resample_returns(self):
        df = self.cleaned_data[
            ["permno", "ticker", "dlycaldt", "adj_close"]
        ].copy()

        df["date"] = pd.to_datetime(df["dlycaldt"]).dt.normalize()

        def calculate_returns(dates, return_col):
            # Use existing weekly/monthly trading dates
            dates = dates[["date"]].copy()
            dates = dates.sort_values("date").reset_index(drop=True)
            dates["period_idx"] = np.arange(len(dates))

            # Extract period-end stock prices
            result = df.merge(dates, on="date", how="inner")
            result = result.sort_values(["permno", "date"])

            group = result.groupby("permno")

            # Calculate period returns
            result[return_col] = group["adj_close"].pct_change(
                fill_method=None
            )

            # Prevent returns from spanning missing periods
            consecutive = group["period_idx"].diff().eq(1)
            result[return_col] = result[return_col].where(consecutive)

            return (
                result.assign(equity=result['permno'])
                [["date", "permno", "equity", return_col]]
                .reset_index(drop=True)
            )

        self.weekly_returns = calculate_returns(
            self.weekly_dates, "weekly_return"
        )

        self.monthly_returns = calculate_returns(
            self.monthly_dates, "monthly_return"
        )

    def _calculate_period_ic(self, factors, returns, dates, return_col):
        # Map next period's return to current formation date
        # duplicates = returns[
        #     returns.duplicated(
        #         ["date", "equity"], keep=False
        #     )
        # ].sort_values(["date", "equity", "permno"])
        #
        # print(duplicates.head(50).to_string(index=False))

        calendar = (
            pd.to_datetime(dates["date"])
            .drop_duplicates()
            .sort_values()
            .reset_index(drop=True)
        )

        date_mapping = dict(zip(
            calendar.iloc[1:],
            calendar.iloc[:-1]
        ))

        forward_returns = returns[
            ["date", "equity", return_col]
        ].copy()

        forward_returns["date"] = pd.to_datetime(
            forward_returns["date"]
        ).map(date_mapping)

        forward_returns = forward_returns.rename(
            columns={return_col: "forward_return"}
        )

        # Merge factors with next-period returns
        factor_data = factors.copy()
        factor_data["date"] = pd.to_datetime(factor_data["date"])

        #--------------------debug---------------------------
        # duplicates = forward_returns[
        #     forward_returns.duplicated(
        #         ["date", "equity"], keep=False
        #     )
        # ].sort_values(["date", "equity"])
        #
        # if not duplicates.empty:
        #     print(duplicates.to_string(index=False))
        #     print("Number of duplicate rows:", len(duplicates))
        #
        #     raise ValueError("Duplicate date-equity returns.")
        #---------------------------------

        if forward_returns.duplicated(["date", "equity"]).any():
            raise ValueError("Duplicate date-equity returns.")

        if factor_data.duplicated(
                ["date", "factor_name", "equity"]
        ).any():
            raise ValueError("Duplicate factor observations.")

        merged = factor_data.merge(
            forward_returns,
            on=["date", "equity"],
            how="inner",
            validate="many_to_one"
        )

        merged = merged.replace([np.inf, -np.inf], np.nan)
        merged = merged.dropna(
            subset=["factor_value", "forward_return"]
        )

        records = []

        # Cross-sectional Rank IC for each factor and date
        for (factor_name, date), group in merged.groupby(
                ["factor_name", "date"]
        ):
            if len(group) < 30:
                continue

            ic = group["factor_value"].corr(
                group["forward_return"],
                method="spearman"
            )

            records.append({
                "date": date,
                "factor_name": factor_name,
                "ic": ic,
                "n_stocks": len(group)
            })

        return pd.DataFrame(
            records,
            columns=["date", "factor_name", "ic", "n_stocks"]
        )

    def calculate_ic(self):
        self.weekly_ic = self._calculate_period_ic(
            self.weekly_factors,
            self.weekly_returns,
            self.weekly_dates,
            "weekly_return"
        )

        self.monthly_ic = self._calculate_period_ic(
            self.monthly_factors,
            self.monthly_returns,
            self.monthly_dates,
            "monthly_return"
        )

        return self.weekly_ic, self.monthly_ic

    def summarize_ic(self):
        def summarize(ic_df):
            result = (
                ic_df.groupby("factor_name")
                .agg(
                    mean_ic=("ic", "mean"),
                    std_ic=("ic", "std"),
                    positive_ratio=("ic", lambda x: (x > 0).mean()),
                    n_periods=("ic", "count"),
                    avg_stocks=("n_stocks", "mean")
                )
                .reset_index()
            )

            result["icir"] = (
                    result["mean_ic"] / result["std_ic"]
            )

            result["abs_icir"] = result["icir"].abs()

            return result.sort_values(
                "abs_icir", ascending=False
            ).reset_index(drop=True)

        self.calculate_ic()

        self.weekly_ic_summary = summarize(self.weekly_ic)
        self.monthly_ic_summary = summarize(self.monthly_ic)

        return self.weekly_ic_summary, self.monthly_ic_summary
