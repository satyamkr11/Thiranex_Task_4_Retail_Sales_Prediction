import unittest

import numpy as np
import pandas as pd

from forecast import FEATURES, clean_transactions, daily_revenue, evaluate, feature_frame


class ForecastTest(unittest.TestCase):
    def test_target_day_and_future_cannot_change_features(self):
        idx = pd.date_range("2020-01-01", periods=150)
        sales = pd.Series(np.arange(150, dtype=float), index=idx)
        cut = idx[43]
        modified = sales.copy()
        modified.loc[cut:] *= 30
        a, b = feature_frame(sales), feature_frame(modified)
        pd.testing.assert_frame_equal(a.loc[:cut, FEATURES], b.loc[:cut, FEATURES])
        self.assertEqual(a.loc[cut, "lag_1"], 42)
        self.assertEqual(a.loc[cut, "lag_7"], 36)
        self.assertEqual(a.loc[cut, "rolling_7"], np.mean(np.arange(36, 43)))
        self.assertEqual(a.loc[cut, "rolling_28"], np.mean(np.arange(15, 43)))
        self.assertNotEqual(a.loc[cut, "revenue"], b.loc[cut, "revenue"])
        self.assertFalse(set(FEATURES) & {"revenue", "Units", "Customers", "Products", "Transactions"})

    def test_gaps_and_cancellations(self):
        rows = [
            ("1", "A", "2020-01-01", 2, 1.0, "UK"),
            ("2", "A", "2020-01-02", 2, 2.5, "UK"),
            ("2", "A", "2020-01-02", 2, 2.5, "UK"),
            ("C3", "A", "2020-01-02", 1, 1.0, "UK"),
            ("4", "A", "2020-01-03", -1, 1.0, "UK"),
            ("5", "A", "2020-01-04", 1, 1.0, "UK"),
        ]
        cleaned = clean_transactions(pd.DataFrame(rows, columns=[
            "InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice", "Country"
        ]))
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(daily_revenue(cleaned).tolist(), [5.0, 0.0])

    def test_reject_noncalendar_series(self):
        sales = pd.Series([1, 2], index=pd.to_datetime(["2020-01-01", "2020-01-03"]))
        with self.assertRaises(ValueError):
            feature_frame(sales)

    def test_chronological_holdout_and_baselines(self):
        idx = pd.date_range("2020-01-01", periods=150)
        sales = pd.Series((100 + np.arange(150) % 7 * 10).astype(float), index=idx)
        frame = feature_frame(sales)
        cv, holdout, preds, chosen = evaluate(frame)
        pd.testing.assert_index_equal(preds.index, frame.iloc[int(len(frame)*0.8):].index)
        self.assertEqual(set(cv["fold"]), {1, 2, 3, 4})
        self.assertEqual(len(holdout), 4)
        self.assertEqual(chosen, "Seasonal naive (previous week)")
        self.assertEqual(holdout.loc[holdout["model"] == chosen, "mae_gbp"].item(), 0)


if __name__ == "__main__":
    unittest.main()
