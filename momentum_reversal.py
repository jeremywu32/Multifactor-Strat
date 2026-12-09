"""Momentum and reversal factors for the project's processed CRSP daily panel.

Based on CICC Equity Factor Construction, Exhibit 04. One month and one
year are 20 and 252 trading sessions. The M and A labels follow the exhibit.
The range factors use summed daily price returns within each tail of the
daily high-low range ranking, taking floor(20% of the window) per tail.
The adjusted high/low ratio measures the daily range. Ties are ordered
chronologically. Days since the yearly high uses the most recent tied high.

The explicit reversal score is the negative of the 20-session return.
Price-limit and earnings-event factors require fields absent from this panel.
Signals use data through the close on the signal date and are available for
subsequent trades. Supply point-in-time membership to restrict both the
daily ranking universe and published signals to actual constituents.

Run from the repository root with Python 3.10+, pandas 1.4+, NumPy and
PyArrow: python momentum_reversal.py --start-date 2015-01-01
Use --input and --membership to select alternate Parquet paths.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

MONTH = 20
YEAR = 252

INPUT_COLUMNS = [
    "permno", "ticker", "dlycaldt", "dlyretx", "adj_open", "adj_close",
    "adj_high", "adj_low", "non_trading_flag",
]
OUTPUT_COLUMNS = ["date", "factor_name", "equity", "factor_value"]
MOMENTUM_REVERSAL_FACTOR_NAMES = {
    "mmt_normal_M": "1-month compounded price return",
    "mmt_normal_A": "1-year compounded price return minus 1-month return",
    "mmt_avg_M": "Closing price relative to 20-session moving average",
    "mmt_avg_A": "Closing price 20 sessions ago relative to yearly moving average",
    "mmt_intraday_M": "1-month intraday momentum",
    "mmt_intraday_A": "1-year intraday momentum excluding the latest month",
    "mmt_overnight_M": "1-month overnight momentum",
    "mmt_overnight_A": "1-year overnight momentum excluding the latest month",
    "mmt_range_M": "1-month range-adjusted momentum",
    "mmt_range_A": "1-year range-adjusted momentum",
    "mmt_route_M": "1-month path-adjusted momentum",
    "mmt_route_A": "1-year path-adjusted momentum",
    "mmt_discrete_M": "1-month information discreteness momentum",
    "mmt_discrete_A": "1-year information discreteness momentum",
    "mmt_sec_rank_M": "1-month cross-sectional rank momentum",
    "mmt_sec_rank_A": "1-year cross-sectional rank momentum",
    "mmt_time_rank_M": "1-month average of trailing yearly price ranks",
    "mmt_highest_days_A": "Trading sessions since the 1-year closing high",
    "rev_normal_M": "1-month reversal (negative compounded price return)",
}


def _range_momentum(ret: pd.Series, price_range: pd.Series, window: int) -> pd.Series:
    result = np.full(len(ret), np.nan)
    if len(ret) < window:
        return pd.Series(result, index=ret.index)

    returns = sliding_window_view(ret.to_numpy(), window)
    ranges = sliding_window_view(price_range.to_numpy(), window)
    valid = np.isfinite(returns).all(axis=1) & np.isfinite(ranges).all(axis=1)
    order = np.argsort(ranges[valid], axis=1, kind="stable")
    ranked_returns = np.take_along_axis(returns[valid], order, axis=1)
    tail = window // 5
    result[np.flatnonzero(valid) + window - 1] = (
        ranked_returns[:, -tail:].sum(axis=1) - ranked_returns[:, :tail].sum(axis=1)
    )
    return pd.Series(result, index=ret.index)


def calculate_momentum_reversal_factors(
    cleaned_data: pd.DataFrame,
    start_date=None,
    end_date=None,
    membership: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return daily signals in the project's four-column long format.

    Rolls use complete windows on the common trading calendar. Date filters
    apply after calculation. With membership omitted, the ranking universe
    is all eligible observations in the input panel on each date.
    """
    start = pd.Timestamp(start_date) if start_date is not None else None
    end = pd.Timestamp(end_date) if end_date is not None else None
    if start is not None and end is not None and start > end:
        raise ValueError("start_date must be on or before end_date.")

    df = cleaned_data[INPUT_COLUMNS].copy()
    df["date"] = pd.to_datetime(df.pop("dlycaldt")).dt.normalize()
    if df[["permno", "date"]].isna().any().any():
        raise ValueError("PERMNO and trading date are required.")
    if df.duplicated(["permno", "date"]).any():
        raise ValueError("Duplicate PERMNO-date observations found.")
    if end is not None:
        df = df.loc[df["date"].le(end)].copy()

    calendar = pd.DatetimeIndex(df["date"].unique()).sort_values()
    if start is not None and len(calendar):
        # The yearly price rank followed by a monthly mean needs the
        # longest lookback (YEAR + MONTH - 1 observations).
        first = max(0, calendar.searchsorted(start) - (YEAR + MONTH - 2))
        calendar = calendar[first:]
        df = df.loc[df["date"].ge(calendar[0])].copy()

    trade = df["non_trading_flag"].eq(0)
    ret = df["dlyretx"]
    df["dlyretx"] = ret.where(trade & np.isfinite(ret) & ret.ge(-1))
    for column in ["adj_open", "adj_close", "adj_high", "adj_low"]:
        price = df[column]
        df[column] = price.where(trade & np.isfinite(price) & price.gt(0))

    df["member"] = True
    if membership is not None:
        df["member"] = False
        intervals = membership[["permno", "mbrstartdt", "mbrenddt"]].copy()
        for column in ["mbrstartdt", "mbrenddt"]:
            intervals[column] = pd.to_datetime(intervals[column]).dt.normalize()
        dates = df[["permno", "date"]].merge(
            intervals, on="permno", how="inner"
        )
        inside = dates["date"].ge(dates["mbrstartdt"]) & (
            dates["mbrenddt"].isna() | dates["date"].le(dates["mbrenddt"])
        )
        member_keys = pd.MultiIndex.from_frame(dates.loc[inside, ["permno", "date"]])
        df["member"] = pd.MultiIndex.from_frame(df[["permno", "date"]]).isin(member_keys)

    df["daily_rank"] = df["dlyretx"].where(df["member"]).groupby(df["date"]).rank(pct=True)
    outputs = []
    for _, stock in df.groupby("permno", sort=False):
        stock = stock.set_index("date")
        stock = stock.reindex(calendar[calendar.slice_indexer(
            stock.index.min(), stock.index.max()
        )])
        ret = stock["dlyretx"]
        close = stock["adj_close"]
        open_price = stock["adj_open"]
        intraday = close.div(open_price).sub(1)
        overnight = open_price.div(close.shift(1)).sub(1)
        price_range = stock["adj_high"].div(stock["adj_low"]).sub(1)
        price_range = price_range.where(price_range.ge(0))
        directions = np.sign(ret)
        daily_rank = stock["daily_rank"]

        # Sum log gross returns for rolling compounding. Any -100% day
        # makes the compounded return -100% for its complete window.
        wiped_out = ret.eq(-1)
        log_gross = np.log1p(ret.mask(wiped_out, 0))
        month_return = np.expm1(log_gross.rolling(MONTH).sum())
        month_return = month_return.mask(
            wiped_out.rolling(MONTH).sum().gt(0) & month_return.notna(), -1
        )
        year_return = np.expm1(log_gross.rolling(YEAR).sum())
        year_return = year_return.mask(
            wiped_out.rolling(YEAR).sum().gt(0) & year_return.notna(), -1
        )

        yearly_price = close.rolling(YEAR)
        values = pd.DataFrame(
            {
                "mmt_normal_M": month_return,
                "mmt_normal_A": year_return - month_return,
                "mmt_avg_M": close / close.rolling(MONTH).mean(),
                "mmt_avg_A": close.shift(MONTH) / yearly_price.mean(),
                "mmt_intraday_M": intraday.rolling(MONTH).sum(),
                "mmt_intraday_A": intraday.shift(MONTH).rolling(YEAR - MONTH).sum(),
                "mmt_overnight_M": overnight.rolling(MONTH).sum(),
                "mmt_overnight_A": overnight.shift(MONTH).rolling(YEAR - MONTH).sum(),
                "mmt_range_M": _range_momentum(ret, price_range, MONTH),
                "mmt_range_A": _range_momentum(ret, price_range, YEAR),
                "mmt_route_M": month_return / ret.abs().rolling(MONTH).sum().replace(0, np.nan),
                "mmt_route_A": year_return / ret.abs().rolling(YEAR).sum().replace(0, np.nan),
                "mmt_discrete_M": directions.rolling(MONTH).mean(),
                "mmt_discrete_A": directions.rolling(YEAR).mean(),
                "mmt_sec_rank_M": daily_rank.rolling(MONTH).mean(),
                "mmt_sec_rank_A": daily_rank.rolling(YEAR).mean(),
                "mmt_time_rank_M": yearly_price.rank(pct=True).rolling(MONTH).mean(),
                "mmt_highest_days_A": yearly_price.apply(
                    lambda prices: np.argmax(prices[::-1]), raw=True
                ),
                "rev_normal_M": -month_return,
            },
            index=stock.index,
        )
        equity = stock["ticker"].astype("string").str.strip()
        publish = stock["member"].eq(True) & stock["non_trading_flag"].eq(0)
        publish &= equity.notna() & equity.ne("")
        if start is not None:
            publish &= stock.index >= start
        values = values.loc[publish].assign(equity=equity.loc[publish])
        long = values.rename_axis("date").reset_index().melt(
            id_vars=["date", "equity"], var_name="factor_code", value_name="factor_value"
        )
        long = long.loc[np.isfinite(long["factor_value"])].copy()
        long["factor_name"] = long.pop("factor_code").map(MOMENTUM_REVERSAL_FACTOR_NAMES)
        outputs.append(long[OUTPUT_COLUMNS])

    if not outputs:
        return pd.DataFrame({
            "date": pd.Series(dtype="datetime64[ns]"),
            "factor_name": pd.Series(dtype="object"),
            "equity": pd.Series(dtype="string"),
            "factor_value": pd.Series(dtype="float64"),
        })
    return pd.concat(outputs, ignore_index=True).sort_values(
        ["date", "equity", "factor_name"], ignore_index=True
    )


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "sp500_data/sp500_processed_data.pq")
    parser.add_argument("--output", type=Path, default=root / "factors/momentum_reversal.pq")
    parser.add_argument("--membership", type=Path, help="Historical S&P 500 membership Parquet")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    args = parser.parse_args()

    membership_path = args.membership
    default_membership = root / "sp500_data/sp500_membership.parquet"
    if membership_path is None and default_membership.is_file():
        membership_path = default_membership
    membership = pd.read_parquet(membership_path) if membership_path is not None else None
    data = pd.read_parquet(args.input, columns=INPUT_COLUMNS)
    factors = calculate_momentum_reversal_factors(
        data, args.start_date, args.end_date, membership
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    factors.to_parquet(args.output, index=False)
    print(f"Saved {len(factors):,} rows to {args.output}")


if __name__ == "__main__":
    main()
