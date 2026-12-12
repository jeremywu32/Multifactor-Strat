from pathlib import Path
from factors import CalculateFactors
from factor_evaluation import FactorEvaluation
from portfolio import PortfolioBuilder
from backtester import Backtester
import gc
import pandas as pd


calculate = True
evaluate = True
backtest = True

BACKTEST_TOP_QUANTILE = 0.10
BACKTEST_COST_BPS = 0.0
BACKTEST_RISK_FREE = 0.015
BACKTEST_BENCHMARK = "equal"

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

        corr_factors = calculator.calculate_corr_factors()

        corr_factors.to_parquet(
            FACTOR_DIR / "corr_factors.pq",
            engine="pyarrow",
            compression="zstd",
            index=False
        )

        print("Correlation factors saved:", corr_factors.shape)

        del corr_factors
        gc.collect()

        vol_factors = calculator.calculate_vol_factors()

        vol_factors.to_parquet(
            FACTOR_DIR / "vol_factors.pq",
            engine="pyarrow",
            compression="zstd",
            index=False
        )

        print("Volatility factors saved:", vol_factors.shape)

        del vol_factors
        gc.collect()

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

        mmt_factors = calculator.calculate_momentum_reversal_factors()
        mmt_factors.to_parquet(
            FACTOR_DIR / "mmt_factors.pq",
            engine="pyarrow",
            compression="zstd",
            index=False
        )

        print("holding cost factor saved:", mmt_factors.shape)

    if evaluate:
        IC_DIR = BASE_DIR / "ic"
        IC_DIR.mkdir(parents=True, exist_ok=True)

        factor_files = sorted(FACTOR_DIR.glob("*.pq"))

        evaluator = None

        for factor_path in factor_files:

            print(f"\nEvaluating: {factor_path.stem}")

            # Load one group of factors
            factors = pd.read_parquet(factor_path)

            # Initialize evaluator only once
            if evaluator is None:
                evaluator = FactorEvaluation(factors)

                # Raw market data is no longer needed
                del evaluator.cleaned_data

            else:
                evaluator.factors = factors
                evaluator._resample_factors()

            # Calculate weekly and monthly IC summary
            weekly_summary, monthly_summary = evaluator.summarize_ic()

            # Save IC summary to Excel
            output_path = IC_DIR / f"{factor_path.stem}_ic.xlsx"

            with pd.ExcelWriter(
                    output_path, engine="openpyxl"
            ) as writer:

                weekly_summary.to_excel(
                    writer,
                    sheet_name="weekly",
                    index=False
                )

                monthly_summary.to_excel(
                    writer,
                    sheet_name="monthly",
                    index=False
                )

            print(f"IC summary saved: {output_path.name}")

            # Release factor-specific data
            del factors
            del weekly_summary, monthly_summary

            del evaluator.factors
            del evaluator.weekly_factors
            del evaluator.monthly_factors

            del evaluator.weekly_ic
            del evaluator.monthly_ic

            del evaluator.weekly_ic_summary
            del evaluator.monthly_ic_summary

            gc.collect()

        # Release remaining cached market returns
        del evaluator
        gc.collect()

        print("\nAll factor evaluations completed.")

    if backtest:
        BACKTEST_DIR = BASE_DIR / "backtest"
        BACKTEST_DIR.mkdir(parents=True, exist_ok=True)

        factor_files = sorted(FACTOR_DIR.glob("*.pq"))
        if not factor_files:
            raise FileNotFoundError(
                f"No factor files in {FACTOR_DIR}. Run the calculate step first."
            )

        builder = PortfolioBuilder(top_quantile=BACKTEST_TOP_QUANTILE)
        universe_mask = builder.membership_mask(builder.calendar)
        summary_rows = []
        holdings_frames = []

        for factor_path in factor_files:
            print(f"\nBacktesting: {factor_path.stem}")
            factors = pd.read_parquet(factor_path)

            for factor_name, group in factors.groupby("factor_name", sort=False):
                holdings = builder.build_holdings(group)
                if holdings.empty:
                    print(f"  {factor_name}: no holdings, skipped.")
                    continue

                schedule = builder.schedule(holdings)
                tester = Backtester(
                    builder.data,
                    schedule,
                    cost_bps=BACKTEST_COST_BPS,
                    risk_free=BACKTEST_RISK_FREE,
                    benchmark=BACKTEST_BENCHMARK,
                    universe_mask=universe_mask,
                )
                row = tester.summary_row(factor_name=factor_name)
                summary_rows.append(row)
                holdings_frames.append(holdings)

                print(
                    f"  {factor_name}: ann.ret {row['annual_return']:.1%}, "
                    f"Sharpe {row['sharpe_ratio']:.2f}, "
                    f"IR {row['information_ratio']:.2f}, "
                    f"turnover {row['avg_monthly_turnover']:.1%}"
                )

            del factors
            gc.collect()

        summary = pd.DataFrame(summary_rows).sort_values(
            "sharpe_ratio", ascending=False
        )
        summary.to_excel(BACKTEST_DIR / "backtest_summary.xlsx", index=False)

        if holdings_frames:
            pd.concat(holdings_frames, ignore_index=True).to_parquet(
                BACKTEST_DIR / "holdings.pq", index=False
            )

        print(f"\nBacktest summary saved: {BACKTEST_DIR / 'backtest_summary.xlsx'}")

