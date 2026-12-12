"""One-day-ahead forecasts from a completed transaction history."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

FEATURES = [
    "weekday", "month", "day_of_month", "lag_1", "lag_7", "lag_14",
    "rolling_7", "rolling_28",
]
REQUIRED = ["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice", "Country"]


def clean_transactions(raw):
    missing = set(REQUIRED) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = raw.copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    for name in ("Quantity", "UnitPrice"):
        data[name] = pd.to_numeric(data[name], errors="coerce")
    data = data.drop_duplicates().dropna(subset=REQUIRED)
    cancelled = data["InvoiceNo"].astype(str).str.upper().str.startswith("C")
    valid = (~cancelled & np.isfinite(data["Quantity"]) & np.isfinite(data["UnitPrice"])
             & (data["Quantity"] > 0) & (data["UnitPrice"] > 0))
    data = data.loc[valid].copy()
    data["revenue"] = data["Quantity"] * data["UnitPrice"]
    return data


def daily_revenue(transactions):
    """Zero-fill dates with no recorded sales; discard first/last observed dates."""
    if transactions.empty:
        raise ValueError("No valid retail transactions")
    daily = transactions.set_index("InvoiceDate")["revenue"].resample("D").sum()
    return daily.iloc[1:-1]


def feature_frame(revenue):
    if not isinstance(revenue.index, pd.DatetimeIndex) or len(revenue) < 2:
        raise ValueError("Revenue must have a regular daily DatetimeIndex")
    expected = pd.date_range(revenue.index[0], revenue.index[-1], freq="D")
    if not revenue.index.equals(expected) or not np.isfinite(revenue).all():
        raise ValueError("Revenue must be finite, with one value per calendar day")
    data = pd.DataFrame({"revenue": revenue, "weekday": revenue.index.dayofweek,
                         "month": revenue.index.month, "day_of_month": revenue.index.day})
    for days in (1, 7, 14):
        data[f"lag_{days}"] = revenue.shift(days)
    for days in (7, 28):
        data[f"rolling_{days}"] = revenue.shift(1).rolling(days).mean()
    return data.dropna()


def predictors(train, evaluation):
    yield "Naive (previous day)", evaluation["lag_1"].to_numpy()
    yield "Seasonal naive (previous week)", evaluation["lag_7"].to_numpy()
    models = {
        "Random forest": RandomForestRegressor(
            n_estimators=150, min_samples_leaf=4, max_depth=8, random_state=42, n_jobs=1
        ),
        "Histogram gradient boosting": HistGradientBoostingRegressor(
            max_iter=120, min_samples_leaf=15, max_leaf_nodes=15, random_state=42
        ),
    }
    for name, model in models.items():
        model.fit(train[FEATURES], train["revenue"])
        yield name, model.predict(evaluation[FEATURES]).clip(min=0)


def scores(actual, pred):
    return {"mae_gbp": mean_absolute_error(actual, pred),
            "rmse_gbp": np.sqrt(mean_squared_error(actual, pred)),
            "r2": r2_score(actual, pred)}


def evaluate(frame):
    """Select by development CV MAE; then score each fixed candidate on holdout."""
    if len(frame) < 80:
        raise ValueError("At least 80 usable calendar dates required")
    boundary = int(len(frame) * 0.8)
    development, holdout = frame.iloc[:boundary], frame.iloc[boundary:]
    cv = []
    for fold, (i, j) in enumerate(TimeSeriesSplit(n_splits=4).split(development), 1):
        train, validation = development.iloc[i], development.iloc[j]
        for name, pred in predictors(train, validation):
            cv.append({"fold": fold, "model": name, **scores(validation["revenue"], pred)})
    cv = pd.DataFrame(cv)
    choice = cv.groupby("model")["mae_gbp"].mean().idxmin()
    holdout_preds = pd.DataFrame({"actual": holdout["revenue"]})
    holdout_scores = []
    for name, pred in predictors(development, holdout):
        holdout_preds[name] = pred
        holdout_scores.append({"model": name, **scores(holdout["revenue"], pred)})
    return cv, pd.DataFrame(holdout_scores), holdout_preds, choice


def forecast_plot(predictions, chosen):
    fig, ax = plt.subplots(figsize=(10, 4))
    predictions["actual"].plot(ax=ax, label="Observed", color="#0f172a")
    predictions[chosen].plot(ax=ax, label=chosen, color="#2563eb", alpha=0.85)
    ax.set(title="Chronological holdout: next-day gross positive sales",
           xlabel="Target date", ylabel="GBP")
    ax.legend()
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    clean = clean_transactions(pd.read_excel(args.workbook))
    frame = feature_frame(daily_revenue(clean))
    cv, results, preds, chosen = evaluate(frame)
    args.out.mkdir(parents=True, exist_ok=True)
    cv.to_csv(args.out / "cv_scores.csv", index=False)
    results.to_csv(args.out / "holdout_scores.csv", index=False)
    preds.to_csv(args.out / "holdout_predictions.csv", index_label="date")
    forecast_plot(preds, chosen).savefig(args.out / "holdout.png", dpi=150)
    print(f"Clean transactions: {len(clean)}; eligible dates: {len(frame)}")
    print(f"Development: {len(frame)-len(preds)} dates; holdout: {len(preds)} dates"
          f" ({preds.index[0]:%Y-%m-%d} to {preds.index[-1]:%Y-%m-%d})")
    print("Selected on expanding-window development MAE:", chosen)
    print(cv.groupby("model")["mae_gbp"].mean().sort_values().to_string())
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
