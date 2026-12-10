from pathlib import Path
from factors import CalculateFactors
import gc


calculate = True
evaluate = True

if __name__ == '__main__':
    # Relative to the current project's main.py
    BASE_DIR = Path(__file__).resolve().parent
    FACTOR_DIR = BASE_DIR / "factors"
    FACTOR_DIR.mkdir(parents=True, exist_ok=True)

    if calculate:
        # Initialize factor calculator
        calculator = CalculateFactors(
            start_date="2016-01-01",
            end_date="2025-12-31"
        )

        # Correlation factors
        # corr_factors = calculator.calculate_corr_factors()
        #
        # corr_factors.to_parquet(
        #     FACTOR_DIR / "corr_factors.pq",
        #     engine="pyarrow",
        #     compression="zstd",
        #     index=False
        # )
        #
        # print("Correlation factors saved:", corr_factors.shape)
        #
        # del corr_factors
        # gc.collect()
        #
        # # Volatility factors
        # vol_factors = calculator.calculate_vol_factors()
        #
        # vol_factors.to_parquet(
        #     FACTOR_DIR / "vol_factors.pq",
        #     engine="pyarrow",
        #     compression="zstd",
        #     index=False
        # )
        #
        # print("Volatility factors saved:", vol_factors.shape)
        #
        # del corr_factors
        # gc.collect()

        liq_factors = calculator.calculate_liquidity_factors()
        liq_factors.to_parquet(
            FACTOR_DIR / "liq_factors.pq",
            engine="pyarrow",
            compression="zstd",
            index=False
        )

        print("liquidity factors saved:", liq_factors.shape)

        del liq_factors
        gc.collect()

        cost_factors = calculator.calculate_distribution_factors()
        cost_factors.to_parquet(
            FACTOR_DIR / "cost_factors.pq",
            engine="pyarrow",
            compression="zstd",
            index=False
        )

        print("holding cost factor saved:", cost_factors.shape)

        del cost_factors
        gc.collect()

    if evaluate:
        pass
