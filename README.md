# Next-day retail sales forecasting

Thiranex Internship · Task 4 · Satyam Kumar Singh

This project forecasts one day's **gross positive sales in GBP** before any transactions from that day are available. It uses the UCI Online Retail workbook and compares two simple baselines with two tree ensembles on an out-of-time holdout.

## What changed

The earlier notebook included same-day units, invoices, products and customers as inputs. Those totals are unavailable at prediction time and can make results unrealistically optimistic. The corrected model uses calendar fields plus completed-day revenue lags (1, 7 and 14 days) and rolling averages (7 and 28 days, both shifted first). Historical notebook revisions remain in Git history.

```text
UCI Excel workbook
  -> Positive, non-cancelled, deduplicated transaction lines
  -> Daily gross positive sales on a complete calendar
  -> Past-only features + known calendar fields
  -> Expanding-window CV on development dates (selection by MAE)
  -> Final chronological holdout (one-day-ahead predictions)
```

## Verified benchmark

Measured on the official workbook using Python 3.13.11 and scikit-learn 1.6.1. Of 541,909 original rows, 524,878 transactions passed cleaning. After date coverage and feature warm-up, 344 dates were eligible: 275 development dates and 69 holdout dates (October 1 through December 8, 2011).

| Model | Dev CV MAE (GBP) | Holdout MAE (GBP) | Holdout RMSE (GBP) | Holdout R² |
| --- | ---: | ---: | ---: | ---: |
| Previous day | 15,919.19 | 24,759.78 | 31,192.29 | -0.4707 |
| Previous week | 10,424.42 | 12,292.68 | 17,395.78 | 0.5426 |
| **Random forest (selected)** | **8,660.72** | **11,660.56** | **16,429.16** | **0.5920** |
| Histogram gradient boosting | 10,067.23 | 14,516.20 | 19,265.07 | 0.4390 |

The selected model's holdout MAE is 5.1% lower than the previous-week baseline for this period. This is a historical comparison, not a guarantee on future data.

![Actual sales and selected random forest prediction across the 69-day holdout](docs/holdout.png)

This is a **rolling one-day-ahead** evaluation. An observed holdout day's revenue can be used for the following day, not for the same day. Each validation fold fits on its earlier training segment. Final models fit once on the first 80% of eligible days and are not updated on holdout days. The selected pipeline is based on four development-fold MAEs, not the holdout ranking.

## Run locally

Use Python 3.13 and install the pinned runtime dependencies in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe forecast.py "data/Online Retail.xlsx"
```

On Linux or macOS use `.venv/bin/python` instead. Download and extract the workbook from [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) into `data/Online Retail.xlsx`. The dataset is not committed. The CLI writes per-fold scores, holdout predictions, holdout scores and a fitted-vs-observed plot under `outputs/` (ignored by Git).

To run the notebook locally, install `requirements-notebook.txt`, start Jupyter Notebook from the repository root, and run [the walkthrough](Thiranex_Task_4_Retail_Sales_Prediction.ipynb) top to bottom. For Colab, open this revision's notebook and upload `forecast.py` plus `Online Retail.xlsx` to the runtime; the first code cell prompts if they are absent. If the runtime lacks dependencies, upload `requirements.txt` as well and run `%pip install -r requirements.txt` in a separate setup cell before running the notebook. The notebook also preserves the monthly, product and country business analysis.

## Data and limitations

- Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5BW33](https://doi.org/10.24432/C5BW33). Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code license: [MIT](LICENSE).
- The target excludes returns, explicitly cancelled invoices and non-positive prices or quantities; it is not net revenue. Calendar days with no qualifying records inside the observed window are treated as zero recorded sales. The first and last observed dates are excluded as potentially incomplete.
- The forecast is a benchmark on one retailer and roughly one year of historical data, not a production-performance promise. Promotions, stockouts, missing ingestion, time-of-day availability and late adjustments were not independently verified.
- GitHub CI runs unit tests on generated fixtures only; it does not download the workbook or claim benchmark scores outside the official-data run.

[GitHub](https://github.com/satyamkr11) · [LinkedIn](https://www.linkedin.com/in/satyam-kumar-singh-439225303)
