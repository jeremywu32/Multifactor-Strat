"""Monthly portfolio construction from the factor panel.

Turns a factor long table (date | factor_name | equity | factor_value) into a
monthly holdings schedule:

    date (execution day) | permno | ticker | weight

Signals are formed at the close of the last trading day of each month and the
position is opened at the NEXT trading day's open, so the execution date is
always strictly after the signal date.

The investment universe is the point-in-time S&P 500 membership on the signal
date. PERMNO is used as the security key internally (a PERMNO may carry several
tickers over its life); the ticker written to the output is the one observed on
the execution date.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "sp500_data" / "sp500_processed_data.pq"
MEMBERSHIP_PATH = BASE_DIR / "sp500_data" / "sp500_membership.parquet"
CACHED_MEMBERSHIP_PATH = (
    BASE_DIR / "cache" / "sp500_historical_constituents_1ee242f0b8.parquet"
)


def load_cleaned_data(columns=None):
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Missing processed data: {DATA_PATH}")
    return pd.read_parquet(DATA_PATH, columns=columns)


def load_membership():
    """Point-in-time S&P 500 membership intervals (permno, mbrstartdt, mbrenddt)."""
    if MEMBERSHIP_PATH.is_file():
        path = MEMBERSHIP_PATH
    elif CACHED_MEMBERSHIP_PATH.is_file():
        path = CACHED_MEMBERSHIP_PATH
    else:
        raise FileNotFoundError(
            "No membership file found. Run wrds_sp500.load_sp500_history()."
        )
    membership = pd.read_parquet(path)
    for column in ["mbrstartdt", "mbrenddt"]:
        membership[column] = pd.to_datetime(membership[column])
    return membership


def trading_calendar(df):
    """Trading dates observed on the market, taken from positive volume rows."""
    return pd.DatetimeIndex(
        df.loc[df["dlyvol"] > 0, "dlycaldt"].unique()
    ).sort_values()


def month_end_dates(calendar):
    """Last trading day of every month."""
    dates = pd.Series(calendar, index=calendar)
    return dates.groupby(calendar.to_period("M")).max().sort_values()


def next_trading_day(calendar, dates):
    """First trading day strictly after each given date."""
    positions = calendar.searchsorted(pd.DatetimeIndex(dates), side="right")
    valid = positions < len(calendar)
    result = pd.Series(pd.NaT, index=pd.DatetimeIndex(dates))
    result.iloc[np.flatnonzero(valid)] = calendar[positions[valid]]
    return result.dropna()


class PortfolioBuilder:
    """Build equal-weighted monthly holdings from a single factor."""

    def __init__(self, top_quantile=0.10, data=None, membership=None):
        if not 0 < top_quantile <= 1:
            raise ValueError("top_quantile must be in (0, 1].")
        self.top_quantile = top_quantile
        self.data = data if data is not None else load_cleaned_data(
            ["permno", "ticker", "dlycaldt", "dlyvol", "dlyopen", "adj_open",
             "adj_close", "dlyretx"]
        )
        self.data["dlycaldt"] = pd.to_datetime(self.data["dlycaldt"])
        self.membership = membership if membership is not None else load_membership()
        self.calendar = trading_calendar(self.data)
        self.month_ends = month_end_dates(self.calendar)
        self.execution = next_trading_day(self.calendar, self.month_ends.values)

        # Ticker observed on each (permno, date); used only for the output.
        self._ticker = (
            self.data.dropna(subset=["ticker"])
            .drop_duplicates(["permno", "dlycaldt"])
            .set_index(["permno", "dlycaldt"])["ticker"]
        )

        # Map historical tickers on each signal date. Ambiguous symbols
        # are skipped rather than assigned to an arbitrary security.
        ticker_rows = self.data.loc[
            self.data["dlycaldt"].isin(self.month_ends),
            ["dlycaldt", "ticker", "permno"],
        ].dropna()
        ticker_rows = ticker_rows.assign(ticker=ticker_rows["ticker"].astype(str).str.strip())
        ticker_rows = ticker_rows.drop_duplicates()
        ticker_rows = ticker_rows.drop_duplicates(["dlycaldt", "ticker"], keep=False)
        self._permno_by_ticker = ticker_rows.set_index(["dlycaldt", "ticker"])["permno"]

        # Adjusted close panel used for the forward-return IC sign.
        self._close = self.data.pivot_table(
            index="dlycaldt", columns="permno", values="adj_close", aggfunc="last"
        )

    # ------------------------------------------------------------------ helpers
    def _members(self, date):
        intervals = self.membership
        inside = (
            intervals["mbrstartdt"].le(date)
            & (intervals["mbrenddt"].isna() | intervals["mbrenddt"].ge(date))
        )
        return set(intervals.loc[inside, "permno"].astype(int))

    def _forward_returns(self):
        """Month-end to month-end close return for every PERMNO."""
        month_end_close = self._close.reindex(pd.DatetimeIndex(self.month_ends))
        return month_end_close.shift(-1) / month_end_close - 1

    def _monthly_ic(self, factor_panel):
        """Cross-sectional Spearman IC indexed by the month-end signal date."""
        forward = self._forward_returns()
        ics = pd.Series(np.nan, index=forward.index, dtype=float)
        for date in factor_panel.index.intersection(forward.index):
            values = factor_panel.loc[date]
            returns = forward.loc[date]
            members = list(self._members(date))
            joined = pd.concat(
                [values.reindex(members), returns.reindex(members)], axis=1
            ).dropna()
            if len(joined) < 30:
                continue
            ics.loc[date] = joined.iloc[:, 0].corr(joined.iloc[:, 1], method="spearman")
        return ics

    def mean_ic(self, factor_panel):
        """Mean cross-sectional Spearman IC for a PERMNO-indexed factor panel."""
        ics = self._monthly_ic(factor_panel).dropna()
        return float(ics.mean()) if not ics.empty else 0.0

    # -------------------------------------------------------------------- public
    def build_holdings(self, factors, direction="auto"):
        """Return the holdings schedule for one factor.

        `factors` is a long table for a single factor_name with the project's
        four columns. Equity can be a ticker or PERMNO. Direction can be
        +1, -1, or "auto", which uses the sign of already-realized ICs
        and defaults to +1 before the first one is available.
        """
        required = {"date", "factor_name", "equity", "factor_value"}
        if not required.issubset(factors.columns):
            raise ValueError(f"factors must contain {sorted(required)}")
        if factors["factor_name"].nunique() != 1:
            raise ValueError("build_holdings expects exactly one factor_name.")

        factor_name = factors["factor_name"].iloc[0]
        panel = factors[["date", "equity", "factor_value"]].copy()
        panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
        panel = panel.loc[panel["date"].isin(self.month_ends)].dropna(
            subset=["equity", "factor_value"]
        )
        equity = panel["equity"].astype(str).str.strip()
        keys = pd.MultiIndex.from_arrays([panel["date"], equity])
        matched = self._permno_by_ticker.reindex(keys).to_numpy()
        numeric = pd.to_numeric(equity, errors="coerce")
        numeric = numeric.where(numeric.isin(self._close.columns))
        panel["permno"] = pd.Series(matched, index=panel.index).fillna(numeric)
        panel = panel.dropna(subset=["permno"])
        panel["permno"] = panel["permno"].astype(int)
        panel = panel.pivot_table(
            index="date", columns="permno", values="factor_value", aggfunc="last"
        ).sort_index()

        if direction == "auto":
            # The previous month's forward return is known at this month's
            # signal close. The current month's forward return is still unknown.
            historical_ic = self._monthly_ic(panel).shift(1).expanding().mean()
        elif direction not in (1, -1):
            raise ValueError("direction must be +1, -1 or 'auto'.")

        records = []
        for signal_date in panel.index:
            ic = historical_ic.get(signal_date, np.nan) if direction == "auto" else np.nan
            rank_direction = (-1 if ic < 0 else 1) if direction == "auto" else direction
            exec_date = self.execution.get(signal_date)
            if exec_date is None:
                continue

            values = panel.loc[signal_date].dropna()
            members = list(self._members(signal_date))
            candidates = values.reindex(members).dropna()
            if len(candidates) < 30:
                continue

            # Opening eligibility uses only prices available at execution.
            price = self.data.loc[
                (self.data["dlycaldt"] == exec_date)
                & self.data["permno"].isin(candidates.index)
                & self.data["adj_open"].gt(0)
                & np.isfinite(self.data["adj_open"]),
                "permno",
            ]
            candidates = candidates[candidates.index.isin(set(price))]
            if candidates.empty:
                continue

            n_select = max(1, int(round(len(candidates) * self.top_quantile)))
            ranked = candidates.sort_values(ascending=rank_direction < 0)
            selected = ranked.iloc[:n_select]

            weight = 1.0 / len(selected)
            for permno in selected.index:
                records.append(
                    {
                        "signal_date": signal_date,
                        "date": exec_date,
                        "permno": int(permno),
                        "ticker": self._ticker.get((permno, exec_date), np.nan),
                        "weight": weight,
                        "factor_name": factor_name,
                        "direction": rank_direction,
                        "mean_ic": ic,
                    }
                )

        columns = [
            "signal_date", "date", "permno", "ticker", "weight",
            "factor_name", "direction", "mean_ic",
        ]
        if not records:
            return pd.DataFrame(columns=columns)
        return (
            pd.DataFrame.from_records(records)[columns]
            .sort_values(["date", "permno"])
            .reset_index(drop=True)
        )

    def schedule(self, holdings):
        """Convert holdings to {execution date: Series(weight indexed by permno)}."""
        if holdings.empty:
            return {}
        return {
            date: group.set_index("permno")["weight"]
            for date, group in holdings.groupby("date", sort=True)
        }

    def membership_mask(self, dates):
        """Boolean DataFrame (date x permno) of point-in-time index membership."""
        permnos = sorted(self.data["permno"].unique())
        mask = pd.DataFrame(False, index=pd.DatetimeIndex(dates), columns=permnos)
        intervals = self.membership
        for date in mask.index:
            inside = intervals.loc[
                intervals["mbrstartdt"].le(date)
                & (intervals["mbrenddt"].isna() | intervals["mbrenddt"].ge(date)),
                "permno",
            ]
            mask.loc[date, mask.columns.isin(inside.astype(int))] = True
        return mask
