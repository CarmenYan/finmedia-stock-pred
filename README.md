# Financial News and Next-Day Stock Direction

Welcome! This is our DATA1030 final project at Brown (Fall 2026), by Carmen Yan, Jiayi Zhou and Hung-Jen Wang.

We asked a simple question: **if you read today's news about a company, can you guess whether its stock closes higher tomorrow?** We tested this on Apple (AAPL) and Johnson & Johnson (JNJ), comparing models that only see past prices with models that also read the news.

Spoiler: the news didn't help as much as we hoped!

## What we did

- **The question:** binary classification. The target is 1 if tomorrow's close is higher than today's, otherwise 0.
- **The data:** daily adjusted prices and Benzinga news from the Alpaca API, January 2020 to October 2026. That's 1,702 trading days per stock.
- **The features:** the last three closing prices, plus the day's average FinBERT scores for negative, neutral and positive news. Days with no news get neutral sentiment. SVM and XGBoost assign news by New York calendar date (`make_df.ipynb`); RF and LR use a shared feature table with a 5 p.m. New York cutoff.
- **The split:** the newest 20% (341 days) is held out for testing. The rest is tuned with five time-ordered folds, always training on the past and checking on the future.
- **The models:** regularized logistic regression, random forest, SVM with an RBF kernel, and XGBoost with early stopping. RF, LR and XGBoost are each run with five random seeds.

## What we found

- **No model beats the majority baseline** (always guessing "up": 54.25% for AAPL, 54.55% for JNJ).
- **Adding news doesn't help consistently.** It moves accuracy a little up or down depending on the model.
- **Most models end up predicting one direction almost every day**, mostly "up" for AAPL and "down" for JNJ.
- **Sentiment does move the predictions in a sensible way** (less negative news leans "up"), but not enough to help on new dates.

## Getting the data

The data files are too big for GitHub, so they live on Google Drive. Download `data.zip`, unzip it in the project root, and you're good to go:

**https://drive.google.com/file/d/1KcK6BuRsoXB4QTyXGvNenAQvH5XVLGGE/view?usp=drive_link**

It includes the raw prices and news, the cleaned news, and the cached FinBERT scores (so you don't have to wait hours for FinBERT to rerun!). Variable definitions are in `data/data_description.txt`.

Want to collect the data yourself? Put your Alpaca keys in a `.env` file (`API_KEY=...` and `SECRET_KEY=...`) and run `src/collect_data.ipynb`. Just note that adjusted prices shift a little after every dividend, so a fresh download won't match our snapshot exactly.

## Running the code

**1. Set up the environment**

```bash
conda env create -f environment.yml
conda activate finmedia-stock-pred
```

**2. Run the notebooks in `src/`, in this order**

1. `collect_data.ipynb`: pull news and prices (skip this if you downloaded `data.zip`)
2. `clean_data.ipynb`: clean the news text
3. `eda.ipynb`: exploratory figures
4. `make_df.ipynb`: build the features and FinBERT scores
5. `svm.ipynb`: SVM model and SHAP
6. `xgboost_model.ipynb`: XGBoost model, permutation importance and SHAP

**3. Run random forest and logistic regression**

```bash
python src/rf_lr_8020_jiayi.py prepare --project-root . --output-dir results/rf_lr_run --skip-legacy-audit
python src/rf_lr_8020_jiayi.py train --project-root . --output-dir results/rf_lr_run --model rf
python src/rf_lr_8020_jiayi.py train --project-root . --output-dir results/rf_lr_run --model lr
python src/rf_lr_8020_jiayi.py evaluate --project-root . --output-dir results/rf_lr_run
```

## What's where

```
├── data/
│   └── data_description.txt          variable definitions (data files are on Google Drive)
├── figures/                          all figures, saved at 300 dpi
├── results/
│   └── xgboost_results.csv           XGBoost scores for every stock, feature set and seed
├── report/
│   ├── midterm_report.pdf
│   └── final_presentation.pdf
├── src/
│   ├── api_exploration/              early API tests (not needed to reproduce results)
│   ├── collect_data.ipynb            pull news and prices from Alpaca
│   ├── clean_data.ipynb              clean news text
│   ├── eda.ipynb                     exploratory figures
│   ├── eda_final_shared_jiayi.py     EDA on the shared RF/LR feature table
│   ├── make_df.ipynb                 build features and FinBERT scores
│   ├── svm.ipynb                     SVM model and SHAP
│   ├── xgboost_model.ipynb           XGBoost model, permutation importance and SHAP
│   └── rf_lr_8020_jiayi.py           random forest and logistic regression
├── .gitignore
├── LICENSE
├── README.md
└── environment.yml
```

## Environment

Everything was run with **Python 3.14.6** and these packages:

- pandas 3.0.3
- numpy 2.4.6
- scikit-learn 1.9.0
- xgboost 3.2.0
- shap 0.52.0
- matplotlib 3.11.0
- transformers 5.20.1
- torch 2.13.0
- pyarrow 26.0.0
- alpaca-py 0.44.0
- python-dotenv 1.2.3
- beautifulsoup4 4.15.0

`environment.yml` installs all of them in one step (see **Running the code** above).

## License

MIT License. Feel free to use and adapt the code! See `LICENSE` for details.