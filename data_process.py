import pandas as pd
import numpy as np
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent

# Raw data path
DATA_PATH = BASE_DIR / "sp500_data" / "sp500_full_data.pq"

# Load data
full_data = pd.read_parquet(DATA_PATH)

processed_data = full_data.copy()

# 1. Identify rows with missing OHLCV
ohlcv_cols = [
    "dlyopen", "dlyhigh", "dlylow",
    "dlyclose", "dlyvol"
]

processed_data["ohlcv_missing_flag"] = (
    processed_data[ohlcv_cols]
    .isna()
    .any(axis=1)
    .astype("int8")
)


# 2. Identify suspicious non-trading observations
price_cols = [
    "dlyopen", "dlyhigh", "dlylow", "dlyclose"
]

all_prices_missing = (
    processed_data[price_cols].isna().all(axis=1)
)

zero_volume = processed_data["dlyvol"].eq(0)
missing_volume = processed_data["dlyvol"].isna()

# Exclude explicit delisting records
is_delisting = (
    processed_data["dlydelflg"]
    .fillna("")
    .astype(str)
    .str.upper()
    .eq("Y")
)

processed_data["non_trading_flag"] = (
    (
        zero_volume |
        (all_prices_missing & missing_volume)
    )
    & ~is_delisting
).astype("int8")


# 1. Missing returns
processed_data["return_missing_flag"] = (
    processed_data[["dlyret", "dlyretx"]]
    .isna().any(axis=1).astype("int8")
)

# 2. Missing or invalid shares outstanding
processed_data["shares_invalid_flag"] = (
    processed_data["shrout"].isna()
    | processed_data["shrout"].le(0)
).astype("int8")

# 3. Missing or invalid adjustment factors
adj_cols = ["dlycumfacpr", "dlycumfacshr"]

processed_data["adjustment_invalid_flag"] = (
    processed_data[adj_cols].isna().any(axis=1)
    | processed_data[adj_cols].le(0).any(axis=1)
).astype("int8")

# 4. Missing ticker
processed_data["ticker_missing_flag"] = (
    processed_data["ticker"].isna()
    | processed_data["ticker"].astype("string")
        .str.strip().eq("").fillna(False)
).astype("int8")

# 5. Missing amount and market cap
processed_data["amount_missing_flag"] = (
    processed_data["dlyprcvol"].isna().astype("int8")
)

processed_data["marketcap_missing_flag"] = (
    processed_data["dlycap"].isna().astype("int8")
)

# 6. Delisting record
processed_data["delisting_flag"] = (
    processed_data["dlydelflg"]
    .astype("string").str.upper().eq("Y")
    .fillna(False).astype("int8")
)

# 7. Zero trading volume
processed_data["zero_volume_flag"] = (
    processed_data["dlyvol"].eq(0).astype("int8")
)

# Check shares outstanding unit
unit_check = (
    processed_data["dlycap"] /
    (processed_data["dlyprc"] * processed_data["shrout"])
)

print("Market cap / (Price * Shrout):", unit_check.median())

# Calculate daily turnover (decimal form)
processed_data["turnover"] = (
    processed_data["dlyvol"] /
    (processed_data["shrout"] * 1000)
)

# Mask invalid observations
processed_data["turnover"] = processed_data["turnover"].where(
    (processed_data["shares_invalid_flag"] == 0)
    & (processed_data["ohlcv_missing_flag"] == 0)
    & (processed_data["zero_volume_flag"] == 0)
    & (processed_data["dlyvol"] >= 0)
)

# Calculate corporate-action-adjusted OHLC
price_cols = [
    "dlyopen",
    "dlyhigh",
    "dlylow",
    "dlyclose"
]

for col in price_cols:
    new_col = col.replace("dly", "adj_")

    processed_data[new_col] = (
        processed_data[col] /
        processed_data["dlycumfacpr"]
    )

    processed_data[new_col] = (
        processed_data[new_col].where(
            (processed_data["adjustment_invalid_flag"] == 0)
            & (processed_data["ohlcv_missing_flag"] == 0)
        )
    )

# Calculate adjusted volume
processed_data["adj_volume"] = (
    processed_data["dlyvol"] *
    processed_data["dlycumfacshr"]
).where(
    (processed_data["adjustment_invalid_flag"] == 0)
    & (processed_data["dlyvol"] >= 0)
)

# 1. Missing adjusted prices
adj_cols = ["adj_open", "adj_high", "adj_low", "adj_close"]

processed_data["adj_price_missing_flag"] = (
    processed_data[adj_cols]
    .isna()
    .any(axis=1)
    .astype("int8")
)

# 2. Missing turnover
processed_data["turnover_missing_flag"] = (
    processed_data["turnover"]
    .isna()
    .astype("int8")
)

# Export processed data
OUTPUT_DIR = BASE_DIR / "sp500_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "sp500_processed_data.pq"

processed_data.to_parquet(
    OUTPUT_PATH,
    engine="pyarrow",
    compression="zstd",
    index=False
)

print(f"Processed data saved to: {OUTPUT_PATH}")
print(f"Data shape: {processed_data.shape}")
