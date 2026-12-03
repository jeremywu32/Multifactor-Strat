"""CICC: Turnover, Price and Return Correlation Factors (9 daily factors).

Input: WRDS CRSP CIZ parquet (.pq or .parquet), 19-field daily panel.
Output: exactly [date, ticker, factor_name, factor_value] in long format.

Method:
- Stock identity for time-series computations is PERMNO, not mutable Ticker.
- Require valid daily OHLC, volume, shares outstanding, return and split factor.
- Turnover = dlyvol / (shrout * 1000), since CRSP shrout is in THOUSANDS.
- Price = dlyclose / dlycumfacpr (split-adjusted close).
- Return = dlyretx (ex-dividend price return).
- Turnover change = first difference, not percent change.
- All factors use 20 paired trading observations; any invalid observation in
  the window makes the factor unavailable (strict min_periods=20).
- Calendar reindexing prevents an absent stock-date observation from silently
  compressing the 20-day lookback window.
- 'post' is aligned to the date the next-day price/return becomes known:
  corr(turnover[s-1], price_or_return[s]) as of s, avoiding look-ahead.

Example:
    python build_turnover_correlation_factors.py \
        --data sp500_full_data.pq --output turnover_corr_factors.pq

The output is a Parquet file, not CSV; it is typically ~20+ million factor
rows, so streaming writes avoid the memory cost of building the whole long
DataFrame in RAM. To load the final four-column DataFrame on a machine with
adequate RAM: factor_df = pandas.read_parquet('turnover_corr_factors.pq')
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

WINDOW = 20

# Factor names exactly as printed in the CICC PDF, Exhibit 40, page 4.
FACTOR_NAMES = {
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

INPUT_COLUMNS = [
    'permno', 'ticker', 'dlycaldt',
    'dlyopen', 'dlyhigh', 'dlylow', 'dlyclose',
    'dlyvol', 'shrout', 'dlyretx', 'dlycumfacpr',
]

_NUMERIC = [
    'dlyopen', 'dlyhigh', 'dlylow', 'dlyclose',
    'dlyvol', 'shrout', 'dlyretx', 'dlycumfacpr',
]


def calculate_one_stock(group: pd.DataFrame, calendar: pd.DatetimeIndex,
                        window: int = WINDOW) -> pd.DataFrame:
    """Return four-column long-format, point-in-time values for ONE PERMNO.

    `group` must contain at most one observation per date; ticker can change
    while PERMNO remains constant. `calendar` is the dataset's master trading
    calendar (the union of all stock trading dates).
    """
    # Reindex BEFORE lag/difference/rolling so missing market sessions remain gaps.
    stock = group.set_index('dlycaldt').sort_index().reindex(calendar)
    ticker = stock['ticker'].astype('string')

    # These are all needed for the specified daily price/volume complete-case
    # policy, even though OHLC open/high/low are not themselves correlated.
    valid = stock[_NUMERIC].notna().all(axis=1)
    numeric = stock[_NUMERIC].apply(pd.to_numeric, errors='coerce')
    valid &= pd.Series(np.isfinite(numeric.to_numpy()).all(axis=1), index=calendar)
    valid &= (stock['shrout'] > 0) & (stock['dlycumfacpr'] > 0)
    valid &= (stock['dlyopen'] > 0) & (stock['dlyhigh'] > 0)
    valid &= (stock['dlylow'] > 0) & (stock['dlyclose'] > 0)
    valid &= (stock['dlyvol'] >= 0)
    valid &= (ticker.notna() & (ticker.str.strip().str.len() > 0)).fillna(False)

    # Preserve missing values; DO NOT fill them or shrink the rolling window.
    turn = (stock['dlyvol'] / (1000.0 * stock['shrout'])).where(valid)
    price = (stock['dlyclose'] / stock['dlycumfacpr']).where(valid)
    ret = stock['dlyretx'].where(valid)
    delta_turn = turn.diff()  # day-t minus day-(t-1) turnover rate

    def corr(x: pd.Series, y: pd.Series) -> pd.Series:
        # Pearson's correlation from exactly the last `window` paired sessions.
        return x.rolling(window=window, min_periods=window).corr(y)

    factors = {
        'corr_price_turn_1M': corr(turn, price),
        # Original PDF: corr(turn_s, price_(s+1)). At date t it can use only
        # s <= t-1, hence corr(turn_(s-1), price_s) ending at t.
        'corr_price_turn_post_1M': corr(turn.shift(1), price),
        'corr_price_turn_prior_1M': corr(turn, price.shift(1)),
        'corr_ret_turn_1M': corr(turn, ret),
        'corr_ret_turn_post_1M': corr(turn.shift(1), ret),
        'corr_ret_turn_prior_1M': corr(turn, ret.shift(1)),
        'corr_ret_turnd_1M': corr(delta_turn, ret),
        'corr_ret_turnd_post_1M': corr(delta_turn.shift(1), ret),
        'corr_ret_turnd_prior_1M': corr(delta_turn, ret.shift(1)),
    }

    chunks = []
    for factor_code, values in factors.items():
        values = values.to_numpy(dtype='float64', copy=True)
        finite = np.isfinite(values) & valid.to_numpy(dtype=bool)
        if not finite.any():
            continue
        # Clamp tiny floating point overshoots at the correlation boundaries.
        vals = np.clip(values[finite], -1.0, 1.0)
        chunks.append(pd.DataFrame({
            'date': calendar[finite],
            'ticker': ticker.iloc[np.flatnonzero(finite)].to_numpy(dtype=str),
            'factor_name': FACTOR_NAMES[factor_code],
            'factor_value': vals,
        }))
    if not chunks:
        return pd.DataFrame({
            'date': pd.Series(dtype='datetime64[ns]'),
            'ticker': pd.Series(dtype='string'),
            'factor_name': pd.Series(dtype='string'),
            'factor_value': pd.Series(dtype='float64'),
        })
    return pd.concat(chunks, ignore_index=True)


def build_factors(input_file: str | Path, output_file: str | Path,
                  window: int = WINDOW, start_date: str | None = None,
                  return_dataframe: bool = False):
    """Compute factors from the entire Parquet and write 4-column Parquet.

    If return_dataframe=True, read back the entire output and return a Pandas
    DataFrame. This can consume a LOT of RAM for a 2.6M-stock-day input.
    Otherwise return the output path (recommended for large input).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    input_file, output_file = Path(input_file), Path(output_file)
    if not input_file.exists():
        raise FileNotFoundError(f'Input parquet not found: {input_file.resolve()}')
    if window < 3:
        raise ValueError('window must be >= 3')
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if input_file.resolve() == output_file.resolve():
        raise ValueError('Output path must be different from input path')

    print(f'Reading {input_file}...')
    df = pd.read_parquet(input_file, columns=INPUT_COLUMNS)
    df['dlycaldt'] = pd.to_datetime(df['dlycaldt'], errors='coerce').dt.normalize()
    if df['dlycaldt'].isna().any():
        raise ValueError('Null or malformed trading dates found in source data.')
    if df['permno'].isna().any():
        raise ValueError('Null PERMNO found in source data.')
    if df.duplicated(['permno', 'dlycaldt']).any():
        raise ValueError('Duplicate (permno, dlycaldt) stock-date observations: resolve before computing factors.')

    for col in _NUMERIC:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df.sort_values(['permno', 'dlycaldt'], inplace=True)
    # Drop exceptional non-market dates (e.g. isolated weekend delisting
    # records) that could otherwise insert spurious gaps for all stocks.
    counts_by_date = df.groupby('dlycaldt').size()
    regular_dates = counts_by_date.index[
        (counts_by_date >= 20) & (counts_by_date.index.dayofweek < 5)
    ]
    calendar = pd.DatetimeIndex(regular_dates).sort_values()
    if calendar.empty:
        raise ValueError('No regular trading dates found in source data.')
    first_output_date = pd.Timestamp(start_date).normalize() if start_date else None
    print(f'{len(df):,} input rows, {df.permno.nunique():,} securities, '
          f'{len(calendar):,} market dates')

    schema = pa.schema([
        pa.field('date', pa.timestamp('ns')),
        pa.field('ticker', pa.string()),
        pa.field('factor_name', pa.string()),
        pa.field('factor_value', pa.float64()),
    ])
    nrows = 0
    nstocks = 0
    with pq.ParquetWriter(output_file, schema=schema, compression='zstd',
                          use_dictionary=['ticker', 'factor_name']) as writer:
        for permno, group in df.groupby('permno', sort=False):
            long = calculate_one_stock(group, calendar, window=window)
            if first_output_date is not None:
                long = long.loc[long['date'].ge(first_output_date)]
            if not long.empty:
                writer.write_table(pa.Table.from_pandas(
                    long, schema=schema, preserve_index=False
                ))
                nrows += len(long)
            nstocks += 1
            if nstocks % 200 == 0:
                print(f'Processed {nstocks:,} securities; {nrows:,} factor rows')

    print(f'Done: {nrows:,} factor rows; saved: {output_file.resolve()}')
    if return_dataframe:
        # Returns exactly date, ticker, factor_name, factor_value.
        return pd.read_parquet(output_file)
    return output_file


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='sp500_full_data.pq',
                        help='input WRDS full data parquet (.pq)')
    parser.add_argument('--output', default='turnover_price_return_factors.pq',
                        help='output four-column factors parquet (.pq)')
    parser.add_argument('--window', type=int, default=20)
    parser.add_argument('--start-date', default=None,
                        help='optional first output date, e.g. 2015-01-01;'
                             ' earlier data is still used for warm-up')
    args = parser.parse_args()
    build_factors(args.data, args.output, window=args.window,
                  start_date=args.start_date)
