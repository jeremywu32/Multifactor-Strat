from __future__ import annotations

import gc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


class FactorModel:
    """Monthly rolling IC-weighted and XGBoost long-only alpha models.

    Factor input: date, factor_name, equity (integer PERMNO), factor_value.
    Also accepts files with an explicit permno column. All internal keys
    and outputs use permno, not ticker.
    Alpha dates are formation dates (after the close), not execution dates.
    """

    GROUPS = ("corr", "cost", "liq", "vol", "mmt")
    FACTOR_COLUMNS = ["date", "factor_name", "permno", "factor_value"]

    def __init__(self, factor_dir=None, data_path=None, top_n=3,
                 ic_window=24, min_ic_periods=18, train_window=36,
                 min_train_periods=24, min_stocks=30, top_pct=0.1,
                 xgb_params=None, batch_size=250_000):
        BASE_DIR = Path(__file__).resolve().parent
        self.factor_dir = Path(factor_dir) if factor_dir is not None else BASE_DIR / "factors"
        self.data_path = Path(data_path) if data_path is not None else BASE_DIR / "sp500_processed_data.pq"
        self.top_n = top_n
        self.ic_window = ic_window
        self.min_ic_periods = min_ic_periods
        self.train_window = train_window
        self.min_train_periods = min_train_periods
        self.min_stocks = min_stocks
        self.top_pct = top_pct
        self.batch_size = batch_size
        if not (0 < min_ic_periods <= ic_window and 0 < min_train_periods <= train_window
                and top_n >= 1 and min_stocks >= 2 and 0 < top_pct <= 1 and batch_size >= 1):
            raise ValueError("Invalid model configuration.")
        self.xgb_params = dict(
            objective="reg:squarederror", n_estimators=150, max_depth=2,
            learning_rate=0.03, min_child_weight=30, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=10.0,
            tree_method="hist", random_state=42, n_jobs=4,
        )
        self.xgb_params.update(xgb_params or {})

    def _get_data(self):
        # Read only required columns; no daily market data retained afterwards.
        df = pd.read_parquet(self.data_path, columns=[
            "permno", "dlycaldt", "adj_close", "dlyvol"
        ])
        df["date"] = pd.to_datetime(df["dlycaldt"]).dt.normalize()
        days = pd.DatetimeIndex(df.loc[df["dlyvol"].gt(0), "date"].dropna().unique()).sort_values()
        self.monthly_dates = days.to_series().groupby(days.to_period("M")).max()
        self.calendar = pd.DatetimeIndex(self.monthly_dates.to_numpy(), name="date")
        if len(self.calendar) < 2:
            raise ValueError("At least two monthly formation dates are required.")
        df = df.loc[df["date"].isin(self.calendar),
                    ["date", "permno", "adj_close", "dlyvol"]].copy()
        df = df.dropna(subset=["date", "permno"])
        df["permno"] = self._normalize_permno(df["permno"])
        if df.duplicated(["date", "permno"]).any():
            raise ValueError("Duplicate date-permno prices.")
        df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce")
        valid_price = df["adj_close"].gt(0) & np.isfinite(df["adj_close"]) & df["dlyvol"].gt(0)
        df = df.loc[valid_price].copy()
        # Align future prices by permanent ID and the common calendar.
        # Do not use stock-level shift alone: it can skip missing months.
        date_mapping = pd.Series(self.calendar[1:], index=self.calendar[:-1])
        df["return_end"] = df["date"].map(date_mapping)
        future = df[["date", "permno", "adj_close"]].rename(
            columns={"date": "return_end", "adj_close": "next_close"})
        df = df.merge(future, on=["return_end", "permno"], how="left", validate="many_to_one")
        df["forward_return"] = df["next_close"] / df["adj_close"] - 1
        df["forward_return"] = df["forward_return"].replace([np.inf, -np.inf], np.nan)
        self.market = df.set_index(["date", "permno"])[
            ["return_end", "forward_return"]].sort_index()
        self.market["target"] = self.market.groupby(level="date")["forward_return"].rank(pct=True)
        del df, future
        gc.collect()

    @staticmethod
    def _normalize_permno(values):
        """Require positive integral permanent security IDs; never parse ticker symbols."""
        ids = pd.to_numeric(values, errors="coerce")
        valid = ids.notna() & np.isfinite(ids) & ids.gt(0) & ids.mod(1).eq(0)
        if not valid.all():
            raise ValueError("Invalid PERMNO: expected positive integer security IDs.")
        return ids.astype("int64")

    def _read_monthly_factors(self, path):
        # Iterate parquet batches so an entire daily factor file need not be
        # loaded into memory. Only month-end observations survive.
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError("Install pyarrow: pip install pyarrow") from exc
        chunks = []
        parquet = pq.ParquetFile(path)
        try:
            names = parquet.schema_arrow.names
            id_col = "permno" if "permno" in names else "equity"
            source_cols = ["date", "factor_name", id_col, "factor_value"]
            if not set(source_cols).issubset(names):
                raise ValueError(f"Unexpected factor schema in {path}: {names}")
            for batch in parquet.iter_batches(batch_size=self.batch_size, columns=source_cols):
                df = batch.to_pandas().rename(columns={id_col: "permno"})
                df["date"] = pd.to_datetime(df["date"]).dt.normalize()
                df = df.loc[df["date"].isin(self.calendar)].copy()
                if not df.empty:
                    df["factor_value"] = pd.to_numeric(df["factor_value"], errors="coerce")
                    df["factor_value"] = df["factor_value"].replace([np.inf, -np.inf], np.nan)
                    df = df.dropna(subset=self.FACTOR_COLUMNS)
                    df["permno"] = self._normalize_permno(df["permno"])
                    chunks.append(df)
                del df, batch
        finally:
            parquet.close()
        if not chunks:
            return pd.DataFrame(columns=self.FACTOR_COLUMNS)
        return pd.concat(chunks, ignore_index=True)

    def _calculate_ic(self, wide):
        # Pairwise complete Spearman correlations, separately by date/factor.
        ic = pd.DataFrame(np.nan, index=self.calendar, columns=wide.columns, dtype=float)
        n_stocks = pd.DataFrame(0, index=self.calendar, columns=wide.columns, dtype=int)
        joined = wide.join(self.market[["forward_return"]])
        for date, group in joined.groupby(level="date", sort=False):
            for col in wide.columns:
                pair = group[[col, "forward_return"]].dropna()
                n_stocks.loc[date, col] = len(pair)
                if len(pair) < self.min_stocks or pair[col].nunique() < 2 or pair["forward_return"].nunique() < 2:
                    continue
                ranks = pair.rank(method="average")
                ic.loc[date, col] = ranks[col].corr(ranks["forward_return"])
        return ic, n_stocks

    def _select_factors(self, ic, factor_group):
        # IC at t uses returns from t to t+1, so at formation t only
        # IC through t-1 can be known (assuming after-close signals).
        rolling_ic = ic.rolling(self.ic_window, min_periods=self.min_ic_periods).mean().shift(1)
        records = []
        for date, row in rolling_ic.iterrows():
            selected = row[row.gt(0)].sort_index().sort_values(ascending=False, kind="stable").head(self.top_n)
            records.extend({"date": date, "factor_group": factor_group,
                            "factor_name": name, "mean_ic": float(value), "rank": rank}
                           for rank, (name, value) in enumerate(selected.items(), 1))
        return pd.DataFrame(records, columns=["date", "factor_group", "factor_name", "mean_ic", "rank"])

    def load_factors(self):
        """Process groups sequentially and retain only ever-selected columns.

        Retain historical observations of those columns even on dates when
        they were not selected: they may be needed for a later XGB fit.
        The union is storage only, never a full-sample feature-selection rule.
        """
        self._get_data()
        selected_tables, feature_tables, ic_tables = [], [], []
        seen = set()
        for factor_group in self.GROUPS:
            path = self.factor_dir / f"{factor_group}_factors.pq"
            print(f"Loading {path.name} ...")
            df = self._read_monthly_factors(path)
            if df.empty:
                warnings.warn(f"No monthly factors in {path.name}.")
                del df
                continue
            if df.duplicated(["date", "permno", "factor_name"]).any():
                raise ValueError(f"Duplicate factor observations in {path.name}.")
            wide = df.pivot(index=["date", "permno"], columns="factor_name", values="factor_value")
            del df
            # Restrict to contemporaneously eligible stocks, not future labels.
            wide = wide.reindex(self.market.index).sort_index(axis=1)
            overlap = seen.intersection(wide.columns)
            if overlap:
                raise ValueError(f"Factor names shared across groups: {overlap}")
            seen.update(wide.columns)
            ic, n_stocks = self._calculate_ic(wide)
            selected = self._select_factors(ic, factor_group)
            selected_tables.append(selected)
            # Keep IC history as a small diagnostic table, including missing ICs.
            ic_long = ic.rename_axis(columns="factor_name").reset_index().melt(id_vars="date", var_name="factor_name", value_name="ic")
            n_long = n_stocks.rename_axis(columns="factor_name").reset_index().melt(id_vars="date", var_name="factor_name", value_name="n_stocks")
            ic_tables.append(ic_long.merge(n_long, on=["date", "factor_name"], validate="one_to_one").assign(factor_group=factor_group))
            cols = selected["factor_name"].drop_duplicates().tolist()
            if cols:
                # Normalize using only the cross section of each formation date.
                features = wide[cols].groupby(level="date").rank(pct=True).astype("float32")
                feature_tables.append(features)
            print(f"  {len(wide.columns)} factors; {len(cols)} ever selected.")
            del wide, ic, n_stocks, ic_long, n_long, selected
            if cols:
                del features
            gc.collect()
        if not feature_tables:
            raise ValueError("No positive rolling IC factors selected; check data and window lengths.")
        self.factor_data = pd.concat(feature_tables, axis=1).sort_index()
        self.selected_factors = pd.concat(selected_tables, ignore_index=True).sort_values(
            ["date", "factor_group", "rank"]).reset_index(drop=True)
        self.ic_history = pd.concat(ic_tables, ignore_index=True)
        del feature_tables, selected_tables, ic_tables
        gc.collect()
        return self.factor_data

    def ic_weighted(self, X, weights):
        weights = weights / weights.sum()
        return X[weights.index].dot(weights).rename("alpha_ic")

    def fit_xgb(self, X_train, y_train):
        from xgboost import XGBRegressor
        model = XGBRegressor(**self.xgb_params)
        model.fit(X_train.to_numpy(), y_train.to_numpy())
        return model

    def predict_xgb(self, model, X):
        return pd.Series(model.predict(X.to_numpy()), index=X.index, name="alpha_xgb")

    def run(self, start_date=None, end_date=None, use_xgb=True):
        if not hasattr(self, "factor_data"):
            self.load_factors()
        scores, used_selections, skipped = [], [], []
        self.model = None
        # Same warm-up for both strategies. Retrain each month because the
        # selected feature names may change at every formation date.
        warmup = max(self.ic_window, self.train_window)
        by_date = {d: g for d, g in self.selected_factors.groupby("date", sort=False)}
        for i in range(warmup, len(self.calendar)):
            date = self.calendar[i]
            if start_date is not None and date < pd.Timestamp(start_date):
                continue
            if end_date is not None and date > pd.Timestamp(end_date):
                continue
            selection = by_date.get(date)
            if selection is None or selection.empty:
                skipped.append((date, "no positive IC factors"))
                continue
            weights = selection.set_index("factor_name")["mean_ic"]
            cols = weights.index.tolist()
            # No forward return filter here: future labels are unknown.
            X_now = self.factor_data.loc[self.factor_data.index.get_level_values("date") == date, cols].dropna()
            if len(X_now) < self.min_stocks:
                skipped.append((date, "insufficient current factor coverage"))
                continue
            if use_xgb:
                past_dates = self.calendar[i - self.train_window:i]
                X_train = self.factor_data.loc[self.factor_data.index.get_level_values("date").isin(past_dates), cols]
                train = X_train.join(self.market[["target", "return_end"]])
                # Label availability guard: only fully realized returns.
                train = train.loc[train["return_end"].le(date)].dropna(subset=cols + ["target"])
                counts = train.groupby(level="date").size()
                valid_dates = counts[counts.ge(self.min_stocks)].index
                train = train.loc[train.index.get_level_values("date").isin(valid_dates)]
                if len(valid_dates) < self.min_train_periods:
                    skipped.append((date, "insufficient labeled training months"))
                    continue
                self.model = self.fit_xgb(train[cols], train["target"])
            result = self.ic_weighted(X_now, weights).to_frame()
            if use_xgb:
                result["alpha_xgb"] = self.predict_xgb(self.model, X_now)
            scores.append(result.reset_index())
            used_selections.append(selection.assign(ic_weight=selection["mean_ic"] / selection["mean_ic"].sum()))
        self.skipped_dates = pd.DataFrame(skipped, columns=["date", "reason"])
        if skipped:
            warnings.warn(f"Skipped {len(skipped)} formation dates; inspect skipped_dates before backtesting.")
        if not scores:
            raise ValueError("No alpha scores generated; check date ranges, coverage and warm-up.")
        self.alpha_scores = pd.concat(scores, ignore_index=True).sort_values(["date", "permno"]).reset_index(drop=True)
        self.used_factors = pd.concat(used_selections, ignore_index=True)
        return self.alpha_scores

    def generate_positions(self, score_col="alpha_ic", top_pct=None):
        """Target positions/weights, and changes at formation dates.

        Missing stocks previously held get an explicit exit request. Actual
        execution (next session, suspensions, delistings) belongs in backtest.
        """
        top_pct = self.top_pct if top_pct is None else top_pct
        if not 0 < top_pct <= 1:
            raise ValueError("top_pct must be in (0, 1].")
        if not hasattr(self, "alpha_scores") or score_col not in self.alpha_scores:
            raise ValueError("Generate the requested alpha scores with run() first.")
        records = []
        previous = set()
        for date, group in self.alpha_scores.groupby("date", sort=True):
            group = group[["date", "permno", score_col]].dropna(subset=[score_col]).copy()
            group = group.sort_values([score_col, "permno"], ascending=[False, True]).reset_index(drop=True)
            n = int(np.ceil(len(group) * top_pct))
            group["rank"] = np.arange(1, len(group) + 1)
            group["position"] = (group["rank"] <= n).astype(int)
            group["weight"] = group["position"] / n
            group["signal"] = group["position"] - group["permno"].isin(previous).astype(int)
            # Explicit exits for previously held stocks absent from this date.
            absent = set(previous) - set(group["permno"])
            if absent:
                exits = pd.DataFrame([{"date": date, "permno": p,
                                       score_col: np.nan, "rank": np.nan,
                                       "position": 0, "weight": 0.0, "signal": -1}
                                      for p in sorted(absent)])
                records.append(exits)
            previous = set(group.loc[group["position"].eq(1), "permno"])
            records.append(group)
        return pd.concat(records, ignore_index=True).sort_values(["date", "permno"]).reset_index(drop=True)

    def save_results(self, output_dir=None):
        if not hasattr(self, "alpha_scores"):
            raise ValueError("Call run() before save_results().")
        output_dir = Path(output_dir) if output_dir is not None else self.factor_dir.parent / "model_results"
        output_dir.mkdir(parents=True, exist_ok=True)
        self.alpha_scores.to_parquet(output_dir / "alpha_scores.pq", index=False)
        self.factor_data.reset_index().to_parquet(output_dir / "selected_factor_data.pq", index=False)
        self.used_factors.to_csv(output_dir / "selected_factors.csv", index=False)
        self.ic_history.to_parquet(output_dir / "monthly_ic_history.pq", index=False)
        self.skipped_dates.to_csv(output_dir / "skipped_dates.csv", index=False)
        self.generate_positions("alpha_ic").to_parquet(output_dir / "positions_ic.pq", index=False)
        if "alpha_xgb" in self.alpha_scores:
            self.generate_positions("alpha_xgb").to_parquet(output_dir / "positions_xgb.pq", index=False)
        return output_dir


if __name__ == "__main__":
    model = FactorModel()
    model.load_factors()
    model.run()
    print(model.save_results())