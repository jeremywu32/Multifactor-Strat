"""Backtest a monthly holdings schedule on daily S&P 500 data.

Adapted from the course backtester (Backtester / BacktestMetrics) with three
changes:

* holdings are supplied as a monthly schedule instead of a daily position
  matrix, and weights drift with prices inside a holding period;
* the benchmark is an S&P 500 constituent portfolio built from the local data,
  not a Yahoo download;
* the metric set adds the excess-return statistics from the group's reference
  framework (information ratio, excess return, win rate, excess drawdown).

Execution convention: a position is opened at the open of the first trading day
after the signal date. On a rebalance date the old holdings earn the
overnight return and the new holdings earn the open-to-close return.
Other days earn close-to-close returns. Trading cost is charged on the execution day as
turnover * cost_bps / 10000, with the one-way turnover
0.5 * sum(|w_new - w_old_drifted|).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DAYS_IN_YEAR = 252


def convert_interest_rate(rate, days1, days2):
    """Annualise / de-annualise a simple interest rate (from the course utils)."""
    if days1 == days2:
        return rate
    return (1 + rate) ** (days2 / days1) - 1


def daily_returns(prices):
    return prices.pct_change(fill_method=None)


class BacktestMetrics:
    """Annual return, volatility, Sharpe, and the excess-return metrics."""

    def __init__(self, risk_free=0.015):
        self.risk_free = risk_free

    def set_returns(self, returns, benchmark_returns=None):
        self.returns = returns.dropna()
        self.benchmark_returns = (
            benchmark_returns.reindex(self.returns.index).fillna(0.0)
            if benchmark_returns is not None else None
        )
        self.compute_st_dev()
        self.compute_annual_return()
        self.compute_max_drawdown()
        self.compute_sharpe_ratio()
        self.compute_excess_metrics()
        self.compute_win_rate()

    def compute_st_dev(self):
        self.annual_st_dev = self.returns.std() * (DAYS_IN_YEAR ** 0.5)

    def compute_annual_return(self):
        total_return = (1 + self.returns).prod() - 1
        self.annual_return = convert_interest_rate(
            total_return, len(self.returns.index), DAYS_IN_YEAR
        )

    def compute_sharpe_ratio(self):
        daily_st_dev = self.returns.std()
        if daily_st_dev == 0 or not np.isfinite(daily_st_dev):
            self.sharpe_ratio = float("nan")
            return
        daily_excess = self.returns.mean() - self.risk_free / DAYS_IN_YEAR
        self.sharpe_ratio = (daily_excess / daily_st_dev) * (DAYS_IN_YEAR ** 0.5)

    def compute_max_drawdown(self):
        navs = (1 + self.returns.fillna(0)).cumprod()
        peak = navs.cummax()
        self.max_drawdown = float(((peak - navs) / peak).max())

    def compute_excess_metrics(self):
        daily_rf = self.risk_free / DAYS_IN_YEAR
        self.excess_returns = self.returns - daily_rf
        excess_navs = (1 + self.excess_returns).cumprod()

        self.excess_annual_return = convert_interest_rate(
            excess_navs.iloc[-1] / excess_navs.iloc[0] - 1,
            len(self.excess_returns),
            DAYS_IN_YEAR,
        )
        self.excess_annual_vol = self.excess_returns.std() * (DAYS_IN_YEAR ** 0.5)
        self.information_ratio = (
            self.excess_annual_return / self.excess_annual_vol
            if self.excess_annual_vol and np.isfinite(self.excess_annual_vol)
            and self.excess_annual_vol != 0 else float("nan")
        )

        peak = excess_navs.cummax()
        self.excess_max_drawdown = float(((peak - excess_navs) / peak).max())

        if self.benchmark_returns is not None:
            active = self.returns - self.benchmark_returns
            tracking_error = active.std() * (DAYS_IN_YEAR ** 0.5)
            active_annual = active.mean() * DAYS_IN_YEAR
            self.active_return = active_annual
            self.tracking_error = tracking_error
            self.active_ir = (
                active_annual / tracking_error
                if tracking_error and tracking_error != 0 else float("nan")
            )
            benchmark_total = (1 + self.benchmark_returns).prod() - 1
            self.benchmark_annual_return = convert_interest_rate(
                benchmark_total, len(self.benchmark_returns), DAYS_IN_YEAR
            )
        else:
            self.active_return = self.tracking_error = self.active_ir = float("nan")
            self.benchmark_annual_return = float("nan")

    def compute_win_rate(self):
        self.win_rate = float((self.returns > 0).mean())
        nonzero = self.excess_returns[self.excess_returns != 0]
        self.excess_win_rate = float((nonzero > 0).mean()) if len(nonzero) else np.nan

    def to_dict(self):
        return {
            "annual_return": self.annual_return,
            "annual_vol": self.annual_st_dev,
            "sharpe_ratio": self.sharpe_ratio,
            "max_drawdown": self.max_drawdown,
            "excess_annual_return": self.excess_annual_return,
            "excess_annual_vol": self.excess_annual_vol,
            "information_ratio": self.information_ratio,
            "excess_max_drawdown": self.excess_max_drawdown,
            "win_rate": self.win_rate,
            "excess_win_rate": self.excess_win_rate,
            "benchmark_annual_return": self.benchmark_annual_return,
            "active_return": self.active_return,
            "tracking_error": self.tracking_error,
            "active_ir": self.active_ir,
        }

    def print_metrics(self, title="Strategy"):
        print(f"{title} results:")
        print(f"Annual return: {self.annual_return:.1%}")
        print(f"Annual st-dev: {self.annual_st_dev:.1%}")
        print(f"Maximum drawdown: {self.max_drawdown:.1%}")
        print(f"Sharpe ratio: {self.sharpe_ratio:.2f}")
        print(f"Excess annual return: {self.excess_annual_return:.1%}")
        print(f"Information ratio: {self.information_ratio:.2f}")
        print(f"Win rate: {self.win_rate:.1%}")
        print(f"Excess max drawdown: {self.excess_max_drawdown:.1%}")


class Backtester:
    """Monthly holdings schedule over daily returns with drifting weights."""

    def __init__(self, data, schedule, cost_bps=0.0, risk_free=0.015,
                 benchmark="equal", universe_mask=None):
        if not 0 <= cost_bps:
            raise ValueError("cost_bps must be non-negative.")
        self.cost_bps = cost_bps
        self.risk_free = risk_free
        self.benchmark_kind = benchmark
        self.universe_mask = universe_mask
        self.schedule = schedule
        self.data = data.copy()
        self.data["dlycaldt"] = pd.to_datetime(self.data["dlycaldt"])
        self._prepare_panels()

    # ------------------------------------------------------------------ panels
    def _prepare_panels(self):
        df = self.data
        self.open_px = df.pivot_table(
            index="dlycaldt", columns="permno", values="adj_open", aggfunc="last"
        ).sort_index()
        self.close_px = df.pivot_table(
            index="dlycaldt", columns="permno", values="adj_close", aggfunc="last"
        ).sort_index()
        self.returns = self.close_px.pct_change(fill_method=None)

        execution_dates = sorted(self.schedule)
        if not execution_dates:
            raise ValueError("The holdings schedule is empty.")
        start = execution_dates[0]
        end = self.close_px.index.max()
        self.dates = self.close_px.index[
            (self.close_px.index >= start) & (self.close_px.index <= end)
        ]

        # Split close-to-close returns at the rebalance day's open.
        open_prices = self.open_px.reindex_like(self.close_px)
        open_to_close = self.close_px / open_prices - 1
        overnight = open_prices / self.close_px.shift(1) - 1
        self.strategy_returns = self._simulate(open_to_close, overnight)

        if self.benchmark_kind == "none":
            self.benchmark_returns = None
        elif self.benchmark_kind == "cap":
            weights = df.pivot_table(
                index="dlycaldt", columns="permno", values="dlycap", aggfunc="last"
            ).reindex(self.dates)
            bench = self._weighted_returns(self.returns, self._universe(weights))
            self.benchmark_returns = bench.reindex(self.strategy_returns.index)
        elif self.benchmark_kind == "equal":
            weights = self.returns.notna().astype(float)
            bench = self._weighted_returns(self.returns, self._universe(weights))
            self.benchmark_returns = bench.reindex(self.strategy_returns.index)
        else:
            raise ValueError("benchmark must be 'equal', 'cap' or 'none'.")

    def _universe(self, weights):
        """Restrict benchmark weights to the investing universe when given."""
        weights = weights.reindex(columns=self.returns.columns)
        if self.universe_mask is not None:
            mask = self.universe_mask.reindex(
                index=weights.index, columns=weights.columns
            )
            weights = weights.where(mask.fillna(False))
        return weights

    @staticmethod
    def _weighted_returns(returns, weights):
        weights = weights.where(weights > 0)
        total = weights.sum(axis=1)
        weighted = (returns * weights).sum(axis=1)
        return (weighted / total.replace(0, np.nan)).fillna(0.0)

    # ---------------------------------------------------------------- simulate
    @staticmethod
    def _held_returns(returns, weights):
        held = returns.reindex(weights.index)
        # Carry a position at its prior mark when a return is unavailable.
        return held.where(np.isfinite(held), 0.0).clip(lower=-1.0)

    def _simulate(self, open_to_close, overnight):
        schedule = self.schedule
        weights = pd.Series(dtype=float)
        records = []
        turnovers = []

        for date in self.dates:
            cost = 0.0
            overnight_return = 0.0
            if date in schedule:
                old_returns = self._held_returns(overnight.loc[date], weights)
                old_at_open = weights * (1 + old_returns)
                old_value = old_at_open.sum()
                overnight_return = float((weights * old_returns).sum())
                new = schedule[date].astype(float)
                new = new[new > 0]
                old = old_at_open / old_value if old_value > 0 else old_at_open
                index = new.index.union(old.index)
                turnover = 0.5 * float(
                    (new.reindex(index, fill_value=0) - old.reindex(index, fill_value=0)).abs().sum()
                )
                turnovers.append({"date": date, "turnover": turnover})
                cost = turnover * self.cost_bps / 10000.0
                weights = new

            if weights.empty:
                records.append({
                    "date": date,
                    "return": (1 + overnight_return) * (1 - cost) - 1,
                    "cost": cost,
                    "n_holdings": 0,
                    "turnover": turnovers[-1]["turnover"] if date in schedule else 0.0,
                })
                continue

            # Return of the holding period: open->close on execution day,
            # close->close afterwards.
            day_returns = (
                open_to_close.loc[date] if date in schedule else self.returns.loc[date]
            )
            held = self._held_returns(day_returns, weights)

            portfolio_return = float((weights * held).sum())

            # Drift the weights with realised prices.
            grown = weights * (1 + held)
            total = grown.sum()
            weights = grown / total if total > 0 else weights

            records.append({
                "date": date,
                "return": (1 + overnight_return) * (1 + portfolio_return - cost) - 1,
                "cost": cost,
                "n_holdings": len(weights),
                "turnover": turnovers[-1]["turnover"] if (date in schedule and turnovers) else 0.0,
            })

        self.daily = pd.DataFrame(records).set_index("date")
        self.turnover = pd.DataFrame(turnovers)
        return self.daily["return"]

    # ------------------------------------------------------------------ results
    @property
    def avg_turnover(self):
        if self.turnover.empty:
            return 0.0
        return float(self.turnover["turnover"].mean())

    @property
    def annual_turnover(self):
        return self.avg_turnover * 12

    def metrics(self):
        result = BacktestMetrics(risk_free=self.risk_free)
        result.set_returns(self.strategy_returns, self.benchmark_returns)
        return result

    def run(self):
        metrics = self.metrics()
        metrics.print_metrics()
        print(f"Average monthly turnover: {self.avg_turnover:.1%}")
        return metrics

    def summary_row(self, factor_name="", extra=None):
        row = self.metrics().to_dict()
        row.update({
            "factor_name": factor_name,
            "avg_monthly_turnover": self.avg_turnover,
            "annual_turnover": self.annual_turnover,
            "cost_bps": self.cost_bps,
        })
        if extra:
            row.update(extra)
        return row
