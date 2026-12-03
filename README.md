# Multifactor-Strat
- **dataset:** sp500_data in parquet, sp500_full_data is raw data from CRSP, sp500_processed_data is processed data, WRDS_CRSP_Processed_Field_Dictionary is the data dictionary for processed_data
- **factors.py:** class for factor calculation, use self.cleaned_data for factor calculation, define factor calculation as calculate_name_factors in the class, return factor dataframe with four columns:
date | factor_name | equity | factor_value. Add factor names in self.factor_names