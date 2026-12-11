# Financial News and Next-Day Stock Direction

Does news sentiment help predict whether a stock closes higher tomorrow? We compare models that use only past prices with models that also use FinBERT news sentiment, for Apple (AAPL) and Johnson & Johnson (JNJ).

DATA1030, Brown University, Fall 2026. Carmen Yan, Jiayi Zhou, Hung-Jen Wang.

## Summary

- **Task:** binary classification. Target = 1 if the next trading day's close is higher than today's, else 0.
- **Data:** daily adjusted prices and Benzinga news from the Alpaca API, January 2020 to October 2026 (1,702 trading days per stock).
- **Features:** three lagged closing prices, plus daily mean FinBERT negative, neutral and positive scores. Days without news use neutral sentiment (0, 1, 0).
- **Split:** the newest 20% (341 days) is the test set. Five expanding time-series folds with a one-day gap are used for tuning.
- **Models:** regularized logistic regression, random forest, RBF SVM, and XGBoost with early stopping. RF, LR and XGBoost use five random seeds.
- **Result:** no model beats the majority-class baseline (54.25% for AAPL, 54.55% for JNJ) on the test set.

## Data

Raw and processed data are not stored on GitHub. Download `data.zip` from Google Drive and unzip it into the project root:

https://drive.google.com/file/d/1KcK6BuRsoXB4QTyXGvNenAQvH5XVLGGE/view?usp=drive_link

It contains `data/raw/` (prices and news), `data/processed/` (cleaned news and cached FinBERT scores), and `data/processed/model_features.parquet` (shared feature table used by RF/LR). See `data/data_description.txt` for variable definitions.

To collect the data yourself instead, add an Alpaca API key to a `.env` file (`API_KEY=...`, `SECRET_KEY=...`) and run `src/collect_data.ipynb`. Adjusted prices change after each dividend, so a new download will differ slightly from the shared snapshot.

## How to run

```bash
conda env create -f environment.yml
conda activate finmedia-stock-pred
```

Run the notebooks in `src/` in this order:

1. `collect_data.ipynb`: pull news and prices (skip if you use `data.zip`)
2. `clean_data.ipynb`: clean news text
3. `eda.ipynb`: exploratory figures
4. `make_df.ipynb`: build features and FinBERT scores (reads the cached scores if present)
5. `svm.ipynb`: SVM model and SHAP
6. `xgboost_model.ipynb`: XGBoost model, permutation importance and SHAP

Random forest and logistic regression:

```bash
python src/rf_lr_8020_jiayi.py prepare --project-root . --output-dir results/rf_lr_run --skip-legacy-audit
python src/rf_lr_8020_jiayi.py train --project-root . --output-dir results/rf_lr_run --model rf
python src/rf_lr_8020_jiayi.py train --project-root . --output-dir results/rf_lr_run --model lr
python src/rf_lr_8020_jiayi.py evaluate --project-root . --output-dir results/rf_lr_run
```

## Repository structure

```
├── data/          data description (data files via Google Drive)
├── figures/       all generated figures
├── results/       model results (CSV) and saved RF/LR runs
├── report/        midterm report and final presentation (PDF)
├── src/           notebooks and scripts
├── .gitignore
├── LICENSE
├── README.md
└── environment.yml
```

## Environment

Python 3.14.6

| Package | Version |
| --- | --- |
| pandas | 3.0.3 |
| numpy | 2.4.6 |
| scikit-learn | 1.9.0 |
| xgboost | 3.2.0 |
| shap | 0.52.0 |
| matplotlib | 3.11.0 |
| transformers | 5.20.1 |
| torch | 2.13.0 |
| pyarrow | 26.0.0 |
| alpaca-py | 0.44.0 |
| python-dotenv | 1.2.3 |
| beautifulsoup4 | 4.15.0 |

## License

MIT License. See `LICENSE`.