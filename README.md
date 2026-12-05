# Multifactor-Strat
- **dataset:** sp500_data in parquet, sp500_full_data is raw data from CRSP, sp500_processed_data is processed data, WRDS_CRSP_Processed_Field_Dictionary is the data dictionary for processed_data
- **factors.py:** class for factor calculation, use self.cleaned_data for factor calculation, define factor calculation as calculate_name_factors in the class, return factor dataframe with four columns:
date | factor_name | equity | factor_value. Add factor names in self.factor_names
- **factor_evaluation.py:** Calculate factor IC and ICIR for first-step factor selecting
- **factor families in factors.py:**
  - `calculate_corr_factors()`: 9 turnover / price / return correlation factors (`CORR_FACTOR_NAMES`), 20-day rolling Pearson correlation
  - `calculate_vol_factors()`: 33 volatility factors (`VOL_FACTOR_NAMES`), trailing windows of 21 / 63 / 126 trading days for 1M / 3M / 6M