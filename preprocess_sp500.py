"""Clean CRSP CIZ S&P 500 daily OHLCV data for reusable factor research.

Install:
    python -m pip install pandas numpy pyarrow

Usage:
    python preprocess_sp500.py --input sp500_full_data.pq
    python preprocess_sp500.py --input sp500_data/sp500_full_data.parquet \
        --output sp500_data/sp500_cleaned_data.pq

Outputs (by default in the input file's directory):
    sp500_cleaned_data.pq       all original market records + standardized factors/flags
    sp500_market_calendar.pq    inferred regular market sessions
    sp500_cleaning_report.csv   per-column quality / data coverage

IMPORTANT: The main cleaned file INTENTIONALLY preserves rows with missing
price/volume (and delisting returns). Downstream factor code should use the
is_valid_* flags and reindex each PERMNO onto the saved market calendar BEFORE
shift/diff/rolling. Dropping rows before rolling would compress time gaps.

CIZ definitions: SHROUT is in thousands of shares and DLYCAP is in thousands
of dollars in the native CRSP release. Because WRDS convenience views can
have different units, the conversion is also checked against price and cap.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

IDENTITY = ['permno', 'dlycaldt']
OHLC = ['dlyopen', 'dlyhigh', 'dlylow', 'dlyclose']
REQUIRED = IDENTITY + [
    'ticker', 'dlyvol', 'shrout', 'dlyret', 'dlyretx',
    'dlyprc', 'dlyprcvol', 'dlycap', 'dlycumfacpr', 'dlycumfacshr',
] + OHLC


def infer_shrout_multiplier(df: pd.DataFrame, unit: str = 'auto') -> tuple[int, float]:
    """Return number of *actual shares* per 'shrout' unit and cap check ratio.

    Given dlycap ($thousands) ~= abs(dlyprc) * shares_outstanding / 1000:
      ratio = dlycap / (abs(dlyprc) * shrout)
    should be near 1 if shrout is thousands, or .001 if it is actual shares.
    """
    if unit not in ('auto', 'thousands', 'shares'):
        raise ValueError('unit must be auto, thousands, or shares')
    check = df[['dlycap', 'dlyprc', 'shrout']].dropna().copy()
    check = check.loc[(check['dlycap'] > 0) & (check['dlyprc'] != 0) &
                      (check['shrout'] > 0)]
    if len(check) > 25000:
        check = check.sample(n=25000, random_state=17)
    ratio = (check['dlycap'] / (check['dlyprc'].abs() * check['shrout']))
    ratio = ratio.replace([np.inf, -np.inf], np.nan).dropna()
    median_ratio = float(ratio.median()) if not ratio.empty else float('nan')

    if unit == 'thousands':
        multiplier = 1000
    elif unit == 'shares':
        multiplier = 1
    else:
        if 0.5 <= median_ratio <= 2:
            multiplier = 1000
        elif 0.0005 <= median_ratio <= 0.002:
            multiplier = 1
        else:
            raise ValueError(
                'Cannot infer SHROUT units from dlycap / (abs(dlyprc) * shrout). '
                f'Median ratio={median_ratio:.6g}. Check your source schema; '
                'then use --shrout-unit thousands or --shrout-unit shares.'
            )
    if np.isfinite(median_ratio):
        expected = 1.0 if multiplier == 1000 else 0.001
        if not 0.5 * expected <= median_ratio <= 2.0 * expected:
            print('WARNING: Observed cap/price/share ratio does not agree '
                  f'with selected share unit (ratio={median_ratio:.6g}).')
    return multiplier, median_ratio


def clean_market_data(raw: pd.DataFrame, *, shrout_unit: str = 'auto',
                      min_securities_per_session: int = 20
                      ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (clean_panel, market_calendar, quality_report).

    No imputation; non-finite numeric entries become NaN; duplicate keys fail
    fast. The original date rows remain so later rolling windows cannot silently
    bridge invalid stock-days.
    """
    df = raw.copy()
    df.columns = df.columns.str.lower().str.strip()
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError(f'Missing required columns: {missing}')

    df['dlycaldt'] = pd.to_datetime(df['dlycaldt'], errors='coerce').dt.normalize()
    if df['dlycaldt'].isna().any() or df['permno'].isna().any():
        raise ValueError('PERMNO and trading date must never be missing/invalid.')
    df['permno'] = pd.to_numeric(df['permno'], errors='raise').astype('int64')
    dupe = df.duplicated(IDENTITY, keep=False)
    if dupe.any():
        raise ValueError(
            f'{dupe.sum():,} rows with duplicate (permno, dlycaldt) keys. '
            'Resolve them explicitly instead of silently dropping observations.'
        )
    df = df.sort_values(IDENTITY, kind='mergesort').reset_index(drop=True)
    df['ticker'] = df['ticker'].astype('string').str.strip().replace('', pd.NA)

    # Numeric coercion and infinity masking, without filling unavailable data.
    numeric_cols = OHLC + [
        'dlyvol', 'shrout', 'dlyret', 'dlyretx', 'dlyprc', 'dlyprcvol',
        'dlycap', 'dlycumfacpr', 'dlycumfacshr',
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    # Infer the master exchange calendar from the dense, weekday records.
    # This does NOT assume every stock has a row on every exchange session.
    day_counts = df.groupby('dlycaldt', sort=True).size()
    cal_dates = day_counts.index[
        (day_counts >= min_securities_per_session) & (day_counts.index.dayofweek < 5)
    ]
    calendar = pd.DataFrame({
        'date': pd.DatetimeIndex(cal_dates),
        'market_session_id': np.arange(len(cal_dates), dtype=np.int32),
    })
    if calendar.empty:
        raise ValueError('No regular market days found. Check your input dates.')
    df['market_session_id'] = df['dlycaldt'].map(
        calendar.set_index('date')['market_session_id']
    ).astype('Int32')
    df['is_regular_session'] = df['market_session_id'].notna()

    # Stock-day data validation: preserve invalid rows for audit / delisting.
    positive_prices = df[OHLC].notna().all(axis=1) & df[OHLC].gt(0).all(axis=1)
    df['is_ohlc_consistent'] = (
        positive_prices &
        df['dlyhigh'].ge(df[OHLC].max(axis=1)) &
        df['dlylow'].le(df[OHLC].min(axis=1))
    )
    df['is_valid_ohlcv'] = (
        positive_prices & df['dlyhigh'].ge(df['dlylow']) &
        df['dlyvol'].ge(0) & df['dlyvol'].notna()
    )
    df['is_valid_adj_factor'] = (
        df['dlycumfacpr'].gt(0) & df['dlycumfacpr'].notna() &
        df['dlycumfacshr'].gt(0) & df['dlycumfacshr'].notna()
    )
    df['is_valid_return'] = df['dlyretx'].notna()
    df['is_valid_amount'] = df['dlyprcvol'].notna() & df['dlyprcvol'].ge(0)

    # Check the capitalization identity to avoid a 1000x turnover mistake.
    share_mult, unit_check = infer_shrout_multiplier(df, shrout_unit)
    print(f'SHROUT multiplier: {share_mult}; cap unit check median={unit_check:.6g}')
    df['shares_outstanding'] = (df['shrout'] * share_mult).where(df['shrout'].gt(0))
    df['market_cap_usd'] = (df['dlycap'] * 1000).where(df['dlycap'].gt(0))
    df['turnover'] = (df['dlyvol'] / df['shares_outstanding']).where(
        df['dlyvol'].ge(0) & df['shares_outstanding'].gt(0)
    )
    df['is_valid_turnover'] = df['turnover'].notna() & np.isfinite(df['turnover'])
    # Daily price-volume product is not transaction-accurate dollar volume.
    df['amount_proxy_usd'] = df['dlyprcvol'].where(df['is_valid_amount'])

    # Corporate-action adjusted OHLC and adjusted volume share-count basis.
    # Adjustment is applied ONLY when factors are positive and the input exists.
    for col in OHLC:
        df['adj_' + col[3:]] = (df[col] / df['dlycumfacpr']).where(
            df[col].gt(0) & df['dlycumfacpr'].gt(0)
        )
    df['adj_volume'] = (df['dlyvol'] * df['dlycumfacshr']).where(
        df['dlyvol'].ge(0) & df['dlycumfacshr'].gt(0)
    )

    # Do NOT use groupby.diff() alone: it would skip completely absent dates.
    # Only compare turnover on truly adjacent inferred market sessions.
    by_stock = df.groupby('permno', sort=False)
    previous_session = by_stock['market_session_id'].shift(1)
    previous_turnover = by_stock['turnover'].shift(1)
    adjacent_session = df['market_session_id'].sub(previous_session).eq(1).fillna(False)
    df['turnover_change'] = (df['turnover'] - previous_turnover).where(adjacent_session)

    df['is_valid_correlation'] = (
        df['is_regular_session'] & df['is_valid_ohlcv'] &
        df['is_valid_adj_factor'] & df['is_valid_turnover'] &
        df['is_valid_return'] & df['ticker'].notna()
    )
    df['is_valid_full_factor_input'] = df['is_valid_correlation'] & df['is_valid_amount']

    # Canonical inputs for Exhibit 40 correlations: already masked, so future
    # factor scripts can use them directly without repeating the data checks.
    df['corr_turnover_input'] = df['turnover'].where(df['is_valid_correlation'])
    df['corr_price_input'] = df['adj_close'].where(df['is_valid_correlation'])
    df['corr_return_input'] = df['dlyretx'].where(df['is_valid_correlation'])
    previous_corr_turn = df.groupby('permno', sort=False)['corr_turnover_input'].shift(1)
    df['corr_turnover_change_input'] = (
        df['corr_turnover_input'] - previous_corr_turn
    ).where(adjacent_session)

    # Record how many original values were missing, rather than erasing them.
    flags = [
        'is_regular_session', 'is_ohlc_consistent', 'is_valid_ohlcv',
        'is_valid_adj_factor', 'is_valid_turnover', 'is_valid_return',
        'is_valid_amount', 'is_valid_correlation', 'is_valid_full_factor_input',
    ]
    report = pd.DataFrame({
        'field': df.columns.astype(str),
        'dtype': df.dtypes.astype(str).values,
        'missing_count': df.isna().sum().values,
        'missing_pct': (df.isna().mean() * 100).round(4).values,
    })
    extra = pd.DataFrame({
        'field': ['__TOTAL_ROWS__', '__STOCKS__', '__SESSIONS__', '__SHROUT_MULTIPLIER__'] +
                 [f'__TRUE_COUNT_{col}__' for col in flags],
        'dtype': ['summary'] * (4 + len(flags)),
        'missing_count': [
            len(df), df['permno'].nunique(), len(calendar), share_mult,
            *[int(df[col].sum()) for col in flags]
        ],
        'missing_pct': [np.nan] * (4 + len(flags)),
    })
    report = pd.concat([report, extra], ignore_index=True)
    return df, calendar, report


def resolve_input_file(value: str | None) -> Path:
    if value:
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Input not found: {path}')
        return path
    here = Path(__file__).resolve().parent
    for candidate in [
        here / 'sp500_full_data.pq',
        here / 'sp500_full_data.parquet',
        here / 'sp500_data' / 'sp500_full_data.pq',
        here / 'sp500_data' / 'sp500_full_data.parquet',
    ]:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError('Could not find sp500_full_data.pq; specify --input PATH')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default=None, help='path to source .pq/.parquet')
    parser.add_argument('--output', default=None, help='path to cleaned .pq/.parquet')
    parser.add_argument('--shrout-unit', choices=['auto', 'thousands', 'shares'],
                        default='auto')
    parser.add_argument('--min-daily-securities', type=int, default=20)
    args = parser.parse_args()
    source = resolve_input_file(args.input)
    output = Path(args.output).expanduser().resolve() if args.output else (
        source.parent / 'sp500_cleaned_data.pq'
    )
    if source == output:
        raise ValueError('Output file cannot overwrite the original input.')
    output.parent.mkdir(parents=True, exist_ok=True)

    print('Reading:', source)
    raw = pd.read_parquet(source)
    print(f'Input rows: {len(raw):,}; columns: {len(raw.columns)}')
    clean, calendar, report = clean_market_data(
        raw,
        shrout_unit=args.shrout_unit,
        min_securities_per_session=args.min_daily_securities,
    )
    clean.to_parquet(output, index=False, compression='zstd')
    calendar_out = output.with_name('sp500_market_calendar.pq')
    report_out = output.with_name('sp500_cleaning_report.csv')
    calendar.to_parquet(calendar_out, index=False)
    report.to_csv(report_out, index=False)

    print('\nOUTPUT SUMMARY')
    print(f'Cleaned panel: {output} ({len(clean):,} rows)')
    print(f'Market calendar: {calendar_out} ({len(calendar):,} sessions)')
    print(f'Quality report: {report_out}')
    for flag in ['is_valid_ohlcv', 'is_valid_correlation', 'is_valid_full_factor_input']:
        print(f'{flag}: {clean[flag].sum():,} / {len(clean):,}')
    print('\nExample: to compute a rolling factor, sort by PERMNO and date,')
    print('reindex each PERMNO to market_calendar.date BEFORE rolling;')
    print('use is_valid_correlation to mask invalid input days.')


if __name__ == '__main__':
    main()
