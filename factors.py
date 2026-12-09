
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
            },
            'VOL_FACTOR_NAMES': {
            'vol_std_1M': '1-month return volatility',
            'vol_std_3M': '3-month return volatility',
            'vol_std_6M': '6-month return volatility',
            'vol_downstd_1M': '1-month downside volatility',
            'vol_downstd_3M': '3-month downside volatility',
            'vol_downstd_6M': '6-month downside volatility',
            'vol_upstd_1M': '1-month upside volatility',
            'vol_upstd_3M': '3-month upside volatility',
            'vol_upstd_6M': '6-month upside volatility',
            'vol_upshadow_avg_1M': '1-month normalized upper shadow, mean',
            'vol_upshadow_avg_3M': '3-month normalized upper shadow, mean',
            'vol_upshadow_avg_6M': '6-month normalized upper shadow, mean',
            'vol_upshadow_std_1M': '1-month normalized upper shadow, standard deviation',
            'vol_upshadow_std_3M': '3-month normalized upper shadow, standard deviation',
            'vol_upshadow_std_6M': '6-month normalized upper shadow, standard deviation',
            'vol_downshadow_avg_1M': '1-month normalized lower shadow, mean',
            'vol_downshadow_avg_3M': '3-month normalized lower shadow, mean',
            'vol_downshadow_avg_6M': '6-month normalized lower shadow, mean',
            'vol_downshadow_std_1M': '1-month normalized lower shadow, standard deviation',
            'vol_downshadow_std_3M': '3-month normalized lower shadow, standard deviation',
            'vol_downshadow_std_6M': '6-month normalized lower shadow, standard deviation',
            'vol_w_downshadow_avg_1M': '1-month Williams lower shadow, mean',
            'vol_w_downshadow_avg_3M': '3-month Williams lower shadow, mean',
            'vol_w_downshadow_avg_6M': '6-month Williams lower shadow, mean',
            'vol_w_downshadow_std_1M': '1-month Williams lower shadow, standard deviation',
            'vol_w_downshadow_std_3M': '3-month Williams lower shadow, standard deviation',
            'vol_w_downshadow_std_6M': '6-month Williams lower shadow, standard deviation',
            'vol_w_upshadow_avg_1M': '1-month Williams upper shadow, mean',
            'vol_w_upshadow_avg_3M': '3-month Williams upper shadow, mean',
            'vol_w_upshadow_avg_6M': '6-month Williams upper shadow, mean',
            'vol_w_upshadow_std_1M': '1-month Williams upper shadow, standard deviation',
            'vol_w_upshadow_std_3M': '3-month Williams upper shadow, standard deviation',
            'vol_w_upshadow_std_6M': '6-month Williams upper shadow, standard deviation',
            },
            'DISTRIBUTION_FACTOR_NAMES': {
                'distribution_ret_avg': 'Mean holding return',
                'distribution_ret_std': 'Holding return standard deviation',
                'distribution_ret_skew': 'Holding return skewness',
                'distribution_ret_kurt': 'Holding return kurtosis',
                'distribution_max_prob_ret': 'Return at the modal holding-cost bucket',
                'distribution_bal': 'Share of holdings near break-even',
                'distribution_profit_l': 'Share of holdings with large gains',
                'distribution_profit_s': 'Share of holdings with small gains',
                'distribution_loss_s': 'Share of holdings with small losses',
                'distribution_loss_l': 'Share of holdings with large losses',
            }
            
            'LIQ_FACTOR_NAMES': {
                'liq_turn_avg_1M': '1-month mean turnover rate',
                'liq_turn_avg_3M': '3-month mean turnover rate',
                'liq_turn_avg_6M': '6-month mean turnover rate',
            
                'liq_turn_std_1M': '1-month turnover rate standard deviation',
                'liq_turn_std_3M': '3-month turnover rate standard deviation',
                'liq_turn_std_6M': '6-month turnover rate standard deviation',
            
                'liq_vstd_1M': '1-month traded value-to-volatility ratio',
                'liq_vstd_3M': '3-month traded value-to-volatility ratio',
                'liq_vstd_6M': '6-month traded value-to-volatility ratio',
            
                'liq_amihud_avg_1M': '1-month Amihud illiquidity, mean',
                'liq_amihud_avg_3M': '3-month Amihud illiquidity, mean',
                'liq_amihud_avg_6M': '6-month Amihud illiquidity, mean',
            
                'liq_amihud_std_1M': '1-month Amihud illiquidity, standard deviation',
                'liq_amihud_std_3M': '3-month Amihud illiquidity, standard deviation',
                'liq_amihud_std_6M': '6-month Amihud illiquidity, standard deviation',
            
                'liq_shortcut_avg_1M': '1-month shortest-path illiquidity, mean',
                'liq_shortcut_avg_3M': '3-month shortest-path illiquidity, mean',
                'liq_shortcut_avg_6M': '6-month shortest-path illiquidity, mean',
            
                'liq_shortcut_std_1M': '1-month shortest-path illiquidity, standard deviation',
                'liq_shortcut_std_3M': '3-month shortest-path illiquidity, standard deviation',
                'liq_shortcut_std_6M': '6-month shortest-path illiquidity, standard deviation',
            },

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

    def calculate_vol_factors(self):
        """Volatility factor family (CICC Equity Factor Construction, Exhibit 16).

        Window lengths are expressed in trading days, using 252 trading days
        per year: 1M = 21, 3M = 63, 6M = 126.

        Factor definitions (per stock, over the trailing window):
            vol_std_*        std of daily returns
            vol_downstd_*    std of daily returns, negative days only
            vol_upstd_*      std of daily returns, positive days only
            vol_upshadow_*   (H - max(O, C)) / H
            vol_downshadow_* (min(O, C) - L) / L
            vol_w_upshadow_* (H - C) / H
            vol_w_downshadow_* (C - L) / L

        Shadows are computed from RAW dly prices rather than the corporate
        action adjusted prices. A split scales O, H, L and C by the same
        factor, so the ratio is invariant to the adjustment; using raw prices
        avoids injecting noise from dlycumfacpr.

        Returns use dlyretx (price return, excluding ordinary dividends),
        matching the correlation factor family which also uses dlyretx.
        """
        factor_names = self.factor_names["VOL_FACTOR_NAMES"]

        # 1. Prepare data
        cols = [
            "permno", "ticker", "dlycaldt",
            "dlyopen", "dlyhigh", "dlylow", "dlyclose",
            "dlyretx"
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

        # 3. Trailing windows in trading days (252 trading days per year)
        windows = {
            "1M": 21,
            "3M": 63,
            "6M": 126,
        }

        all_factors = []

        # 4. Calculate each stock separately
        for permno, group in df.groupby("permno", sort=False):

            group = group.set_index("dlycaldt")

            # Preserve missing trading days
            stock_calendar = calendar[
                (calendar >= group.index.min())
                & (calendar <= group.index.max())
                ]
            group = group.reindex(stock_calendar)

            # Mask invalid market observations. This mask is deliberately
            # independent of turnover: a volatility factor must not become
            # unavailable merely because the stock did not trade that day.
            valid = (
                group["dlyopen"].notna()
                & group["dlyhigh"].notna()
                & group["dlylow"].notna()
                & group["dlyclose"].notna()
                & group["dlyretx"].notna()
            )

            # Prices must be strictly positive.
            price_positive = (
                (group["dlyopen"] > 0)
                & (group["dlyhigh"] > 0)
                & (group["dlylow"] > 0)
                & (group["dlyclose"] > 0)
            )
            valid = valid & price_positive

            # Plausibility check on the daily low. CRSP records a handful of
            # corrupted lows (0.0001 on the 2010-05-06 flash crash, 8.00 on
            # 2015-08-24) that are far below the open and close. Such a low
            # would explode the shadow ratios and then contaminate every
            # trailing window that contains it. A real daily low is never
            # below half of the lower of the open and close.
            body_low = group[["dlyopen", "dlyclose"]].min(axis=1)
            valid = valid & (group["dlylow"] >= 0.5 * body_low)

            ret = group["dlyretx"].where(valid)
            open_ = group["dlyopen"].where(valid)
            high = group["dlyhigh"].where(valid)
            low = group["dlylow"].where(valid)
            close = group["dlyclose"].where(valid)

            # Daily normalized shadows
            up_shadow = (high - pd.concat(
                [open_, close], axis=1).max(axis=1)) / high
            down_shadow = (pd.concat(
                [open_, close], axis=1).min(axis=1) - low) / low
            w_up_shadow = (high - close) / high
            w_down_shadow = (close - low) / low

            # 5. Calculate every factor for every window length
            factors = {}

            for tag, window in windows.items():

                # Rolling window must be fully observed. `min_periods` on a
                # rolling operation counts NON-MISSING observations, so the
                # downside/upside series below (which mask out half the
                # days) would never reach `window` valid values. The
                # observed-window test is therefore applied separately.
                observed = ret.rolling(
                    window=window, min_periods=window
                ).count()

                # Return volatility over the full window
                factors[f"vol_std_{tag}"] = ret.rolling(
                    window=window, min_periods=window
                ).std()

                # Downside volatility: negative days only. The window is
                # required to be fully observed, but the standard deviation
                # is taken over the negative days it contains.
                downside = ret.where(ret < 0)
                factors[f"vol_downstd_{tag}"] = downside.rolling(
                    window=window, min_periods=2
                ).std().where(observed == window)

                # Upside volatility: positive days only
                upside = ret.where(ret > 0)
                factors[f"vol_upstd_{tag}"] = upside.rolling(
                    window=window, min_periods=2
                ).std().where(observed == window)

                # Normalized shadow statistics
                factors[f"vol_upshadow_avg_{tag}"] = up_shadow.rolling(
                    window=window, min_periods=window
                ).mean()
                factors[f"vol_upshadow_std_{tag}"] = up_shadow.rolling(
                    window=window, min_periods=window
                ).std()

                factors[f"vol_downshadow_avg_{tag}"] = down_shadow.rolling(
                    window=window, min_periods=window
                ).mean()
                factors[f"vol_downshadow_std_{tag}"] = down_shadow.rolling(
                    window=window, min_periods=window
                ).std()

                factors[f"vol_w_upshadow_avg_{tag}"] = w_up_shadow.rolling(
                    window=window, min_periods=window
                ).mean()
                factors[f"vol_w_upshadow_std_{tag}"] = w_up_shadow.rolling(
                    window=window, min_periods=window
                ).std()

                factors[f"vol_w_downshadow_avg_{tag}"] = w_down_shadow.rolling(
                    window=window, min_periods=window
                ).mean()
                factors[f"vol_w_downshadow_std_{tag}"] = w_down_shadow.rolling(
                    window=window, min_periods=window
                ).std()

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

    @staticmethod
    def _initialize_distribution(price, turn, bucket_width=0.005):
        """Grinblatt & Han (2005), Eq. (4), finite-history normalization.

        Inputs are chronological, with turnover expressed as a replacement
        probability in [0, 1]. Return log-price bucket IDs, probability mass,
        and the observed historical coverage before normalization.
        """
        price = np.asarray(price, dtype=float)
        turn = np.asarray(turn, dtype=float)
        if (price.ndim != 1 or price.shape != turn.shape or not len(price)
                or not np.isfinite(price).all() or (price <= 0).any()
                or not np.isfinite(turn).all() or (turn < 0).any()
                or (turn > 1).any()):
            raise ValueError("Invalid initialization price or turnover.")

        # Weight of shares bought on day s and surviving through the last day.
        survival = np.r_[np.cumprod((1 - turn[:0:-1]))[::-1], 1.0]
        weights = turn * survival
        coverage = float(weights.sum())
        if coverage <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0), coverage

        # Fixed log grid anchored at price 1: does not use future prices.
        bucket_ids = np.rint(np.log(price) / np.log1p(bucket_width)).astype(np.int64)
        bucket_ids, inverse = np.unique(bucket_ids, return_inverse=True)
        weights = np.bincount(inverse, weights=weights / coverage)
        active = weights > 0
        return bucket_ids[active], weights[active], coverage

    @staticmethod
    def _update_distribution(bucket_ids, weights, new_price, turn,
                             bucket_width=0.005):
        """Decay old holdings and add today's acquisitions at adjusted close."""
        if turn == 0:
            return bucket_ids, weights

        new_id = int(np.rint(np.log(new_price) / np.log1p(bucket_width)))
        if turn == 1:
            return np.array([new_id], dtype=np.int64), np.array([1.0])

        weights *= (1 - turn)
        idx = np.searchsorted(bucket_ids, new_id)
        if idx < len(bucket_ids) and bucket_ids[idx] == new_id:
            weights[idx] += turn
        else:
            bucket_ids = np.insert(bucket_ids, idx, new_id)
            weights = np.insert(weights, idx, turn)

        return bucket_ids, weights

    @staticmethod
    def _get_distribution_statistics(bucket_ids, weights, current_price,
                                     bucket_width=0.005):
        """Ten CICC Exhibit 52 factors, using weighted population moments."""
        # Normalize a temporary array only to remove floating-point drift.
        weights = weights / weights.sum()
        prices = np.exp(bucket_ids * np.log1p(bucket_width))
        ret = current_price / prices - 1
        mean = np.dot(weights, ret)
        centered = ret - mean
        std = np.sqrt(np.dot(weights, centered ** 2))

        skew = kurt = np.nan
        if std > 1e-12:
            standardized = centered / std
            skew = np.dot(weights, standardized ** 3)
            kurt = np.dot(weights, standardized ** 4) - 3

        # Assign each boundary to exactly one interval.
        return {
            "distribution_ret_avg": mean,
            "distribution_ret_std": std,
            "distribution_ret_skew": skew,
            "distribution_ret_kurt": kurt,
            "distribution_max_prob_ret": ret[np.argmax(weights)],
            "distribution_bal": weights[(ret >= -0.02) & (ret <= 0.02)].sum(),
            "distribution_profit_l": weights[ret > 0.10].sum(),
            "distribution_profit_s": weights[(ret > 0.02) & (ret <= 0.10)].sum(),
            "distribution_loss_s": weights[(ret >= -0.10) & (ret < -0.02)].sum(),
            "distribution_loss_l": weights[ret < -0.10].sum(),
        }

    def calculate_distribution_factors(self, init_window=1260,
                                       bucket_width=0.005,
                                       min_init_coverage=0.0):
        """Holding cost distribution factors (CICC Exhibit 52).

        Initialize with Grinblatt & Han (2005), Eq. (4), over init_window
        trading days, then update recursively with daily turnover. Publish
        end-of-day factors starting on the next valid day after initialization.

        Turnover must be a decimal (1% = 0.01); ratios above 1 are capped at 1
        for the linear replacement model. Unknown observations reset the state;
        explicit zero-turnover observations with valid prices preserve it.
        Flagged rows never produce factors. min_init_coverage optionally rejects
        initializations with insufficient observed mass; no cutoff by default.
        Initialization diagnostics are stored in self.distribution_init_diagnostics.
        """
        if (not isinstance(init_window, (int, np.integer)) or init_window < 1
                or not np.isfinite(bucket_width) or bucket_width <= 0
                or not np.isfinite(min_init_coverage)
                or not 0 <= min_init_coverage <= 1):
            raise ValueError("Invalid distribution factor parameters.")

        factor_names = self.factor_names["DISTRIBUTION_FACTOR_NAMES"]
        result_cols = ["date", "factor_name", "equity", "factor_value"]

        # 1. Prepare data
        cols = ["permno", "ticker", "dlycaldt", "turnover", "adj_close",
                "ohlcv_missing_flag"]
        df = self.cleaned_data[cols].copy()
        df["dlycaldt"] = pd.to_datetime(df["dlycaldt"])
        if df["dlycaldt"].isna().any():
            raise ValueError("Missing trading dates.")
        df = df.sort_values(["permno", "dlycaldt"])
        if df.duplicated(["permno", "dlycaldt"]).any():
            raise ValueError("Duplicate PERMNO-date observations found.")

        # 2. Construct common trading calendar
        calendar = pd.DatetimeIndex(df["dlycaldt"].unique()).sort_values()
        all_factors = []
        diagnostics = []
        start_date = pd.Timestamp(self.start_date) if self.start_date is not None else None
        end_date = pd.Timestamp(self.end_date) if self.end_date is not None else None

        # 3. Calculate each stock separately
        for permno, group in df.groupby("permno", sort=False):
            group = group.set_index("dlycaldt")
            stock_calendar = calendar[(calendar >= group.index.min()) &
                                      (calendar <= group.index.max())]
            group = group.reindex(stock_calendar)
            if end_date is not None:
                group = group.loc[group.index <= end_date]
            price = group["adj_close"].to_numpy(dtype=float, na_value=np.nan)
            raw_turn = group["turnover"].to_numpy(dtype=float, na_value=np.nan)
            flag = group["ohlcv_missing_flag"].eq(0).fillna(False).to_numpy(dtype=bool)
            price_valid = np.isfinite(price) & (price > 0)
            turn_valid = np.isfinite(raw_turn) & (raw_turn >= 0)
            valid = price_valid & turn_valid & flag
            # An explicit zero turnover with a valid close can be carried
            # through even if OHLCV is flagged, but never published then.
            known_zero = price_valid & turn_valid & (raw_turn == 0)
            usable = valid | known_zero
            turn = np.clip(raw_turn, 0, 1)
            records = []
            bucket_ids = weights = None
            segment_start = 0

            # 4. Initialize and recursively update the distribution
            for t in range(len(group)):
                if not usable[t]:
                    # Unknown trading activity cannot be treated as zero.
                    bucket_ids = weights = None
                    segment_start = t + 1
                    continue

                if weights is None:
                    if t - segment_start + 1 < init_window:
                        continue
                    lo = t - init_window + 1
                    ids, mass, coverage = self._initialize_distribution(
                        price[lo:t + 1], turn[lo:t + 1], bucket_width)
                    if coverage <= 0 or coverage < min_init_coverage:
                        continue
                    bucket_ids, weights = ids, mass
                    diagnostics.append({"permno": permno, "date": group.index[t],
                                        "coverage": coverage})
                    continue  # First factor is on the next trading day.

                bucket_ids, weights = self._update_distribution(
                    bucket_ids, weights, price[t], turn[t], bucket_width)

                # 5. Calculate factors only on requested, valid output dates.
                date = group.index[t]
                if not valid[t] or (start_date is not None and date < start_date):
                    continue
                factors = self._get_distribution_statistics(
                    bucket_ids, weights, price[t], bucket_width)
                factors["date"] = date
                factors["equity"] = group["ticker"].iloc[t]
                records.append(factors)

            # 6. Convert stock-level factors into the existing long format.
            if not records:
                continue
            factor_df = pd.DataFrame.from_records(records)
            long_df = factor_df.melt(
                id_vars=["date", "equity"],
                value_vars=list(factor_names.keys()),
                var_name="factor_code", value_name="factor_value")
            long_df = long_df.dropna(subset=["equity", "factor_value"])
            long_df["factor_name"] = long_df["factor_code"].map(factor_names)
            all_factors.append(long_df[result_cols])

        self.distribution_init_diagnostics = pd.DataFrame(
            diagnostics, columns=["permno", "date", "coverage"])

        # 7. Concatenate all securities and preserve the four-column API.
        if not all_factors:
            return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"),
                                 "factor_name": pd.Series(dtype=object),
                                 "equity": pd.Series(dtype=object),
                                 "factor_value": pd.Series(dtype=float)})
        result = pd.concat(all_factors, ignore_index=True)
        return result.sort_values(["date", "equity", "factor_name"]).reset_index(drop=True)
    
    def calculate_liquidity_factors(self):
        """Liquidity factor family (CICC Equity Factor Construction, Exhibit 28).

        Trailing windows of 21, 63 and 126 trading days.

        Daily traded value is proxied by CRSP dlyprcvol.
        Returns use dlyretx, excluding ordinary dividends.
        """

        factor_names = self.factor_names["LIQ_FACTOR_NAMES"]

        # 1. Prepare data
        cols = [
            "permno", "ticker", "dlycaldt",
            "turnover", "dlyprcvol", "dlyretx",
            "dlyopen", "dlyhigh", "dlylow", "dlyclose"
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

        # 3. Define trailing windows
        windows = {
            "1M": 21,
            "3M": 63,
            "6M": 126,
        }

        all_factors = []

        # 4. Calculate each stock separately
        for permno, group in df.groupby("permno", sort=False):

            group = group.set_index("dlycaldt")

            stock_calendar = calendar[
                (calendar >= group.index.min())
                & (calendar <= group.index.max())
            ]

            group = group.reindex(stock_calendar)

            # Extract and validate daily variables
            turn = group["turnover"]
            turn = turn.where(np.isfinite(turn) & (turn >= 0))

            value = group["dlyprcvol"]
            value = value.where(np.isfinite(value) & (value >= 0))

            ret = group["dlyretx"]
            ret = ret.where(np.isfinite(ret))

            open_ = group["dlyopen"]
            high = group["dlyhigh"]
            low = group["dlylow"]
            close = group["dlyclose"]

            # Validate OHLC observations
            valid_ohlc = (
                np.isfinite(open_)
                & np.isfinite(high)
                & np.isfinite(low)
                & np.isfinite(close)
                & (open_ > 0)
                & (high > 0)
                & (low > 0)
                & (close > 0)
                & (high >= open_)
                & (high >= close)
                & (low <= open_)
                & (low <= close)
                & (low >= 0.5 * pd.concat(
                    [open_, close], axis=1
                ).min(axis=1))
            )

            # Positive traded value for division
            positive_value = value.where(value > 0)

            # Daily Amihud illiquidity
            amihud = ret.abs() / positive_value

            # Daily shortest-path illiquidity
            shortest_path = (
                2 * (high - low) - (open_ - close).abs()
            ).where(valid_ohlc)

            shortcut = shortest_path / positive_value

            # Remove nonfinite ratios
            amihud = amihud.where(np.isfinite(amihud))
            shortcut = shortcut.where(np.isfinite(shortcut))

            # 5. Calculate factors for every window
            factors = {}

            for tag, window in windows.items():

                # Mean turnover
                factors[f"liq_turn_avg_{tag}"] = turn.rolling(
                    window=window, min_periods=window
                ).mean()

                # Turnover standard deviation
                factors[f"liq_turn_std_{tag}"] = turn.rolling(
                    window=window, min_periods=window
                ).std()

                # Traded value-to-volatility ratio
                traded_value = value.rolling(
                    window=window, min_periods=window
                ).sum()

                volatility = ret.rolling(
                    window=window, min_periods=window
                ).std()

                factors[f"liq_vstd_{tag}"] = (
                    traded_value /
                    volatility.where(volatility > 0)
                )

                # Mean Amihud illiquidity
                factors[f"liq_amihud_avg_{tag}"] = amihud.rolling(
                    window=window, min_periods=window
                ).mean()

                # Amihud illiquidity standard deviation
                factors[f"liq_amihud_std_{tag}"] = amihud.rolling(
                    window=window, min_periods=window
                ).std()

                # Mean shortest-path illiquidity
                factors[f"liq_shortcut_avg_{tag}"] = shortcut.rolling(
                    window=window, min_periods=window
                ).mean()

                # Shortest-path illiquidity standard deviation
                factors[f"liq_shortcut_std_{tag}"] = shortcut.rolling(
                    window=window, min_periods=window
                ).std()

            # 6. Combine stock-level factors
            factor_df = pd.DataFrame(
                factors, index=group.index
            )

            factor_df = factor_df.replace(
                [np.inf, -np.inf], np.nan
            )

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
        result_cols = [
            "date", "factor_name", "equity", "factor_value"
        ]

        if not all_factors:
            return pd.DataFrame(columns=result_cols)

        result = pd.concat(all_factors, ignore_index=True)

        result = result.sort_values(
            ["date", "equity", "factor_name"]
        ).reset_index(drop=True)

        return result
