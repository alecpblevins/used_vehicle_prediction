# Used Vehicle Price Prediction

**A Hedonic Pricing Model for Craigslist Listings**

STA 334 - Statistical Consulting | Alec Blevins | Fall 2026

A pricing benchmark for a hypothetical used-car dealership, built from ~427k Craigslist listings. The project estimates what asking price is typical for comparable vehicles, ranks the attributes that drive price, and flags listings priced far from comparable inventory. 

## Business Problem

> *"Given a vehicle's characteristics, what asking price is typical for comparable listings, and which attributes are associated with higher posted prices?"*

**Statistical Goals**
1. Estimate a hedonic pricing model on Craigslist used-vehicle listings. 
2. Quantify how much each attribute contributes to posted price. 
3. Flag listings whose asking price deviates substantially from comparable inventory. 

**Interpretation caveat:** `price` is the seller's *asking price*, not the sale price. Results describe how *posted* prices vary with vehicle characteristics. 

## Key Findings 
- **Best Model:** Gradient boosting reache a test $R^2$ of ~0.79 on `log_price` (RMSE 0.326), vs. 0.69 for OLS (RMSE 0.396). 
- **What drives price:** `year` and `odometer` dominate (SHAP), each contributing roughly 2x the next-best feature. Cylinders, drive type, and body type come next. Geography matters least. 
- **Depreciation:** About **$1,046 per year of age** and **$445 per 10,000 miles** on a representative listing. 
- **Dealer vs. private:** Dealer listings post ~12.6% higher than comparable private-party listings. A dealer-only sensitivity model shows this does not confound the other coefficients. 
- **Pricing band:** An 80% prediction band covered only 69.5% of the test set, because residuals grew over the time-ordered split (see Limitations). 

## Data
- **Source:** [Craigslist Used Cars dataset (Kaggle)](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data)
- **Raw Size:** 426,880 listings x 26 columns, posted April-May 2021. 
- **Not included in this repo.** Due to size, download `vehicles.csv` and place it at `vehicle_data/raw/vehicles.csv`. 

### Cleaning pipeline (`02_features.ipynb`)

| Filter | Rows remaining |
|---|---|
| Raw data | 426,880 |
| `title_status == "clean"` | 405,117 |
| Price $1,000 - $150,000 | 360,978 |
| Year 2008 - 2022 | 277,092 |
| Odometer 1,000 - 180,000 | 258,336 |
| Condition not `fair` or `salvage` | **257,781 (60.4%)** |

### Derived features
| Feature | Description |
|---|---|
| `is_dealer` | Dealer (`/ctd/`) vs. private (`/cto/`), from the listing URL |
| `census_region` | US Census region mapped from `state` |
| `dist_to_major_metro` | Haversine distance (miles) to the nearest of 20 US metro centers |
| `log_price` | Modeling target, `log(price)` |

## Repository Structure

```
used_vehicle_prediction/
├── notebooks/
│   ├── final_project_proposal.ipynb
│   ├── 01_eda.ipynb
│   ├── 02_features.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_analysis.ipynb
├── vehicle_data/          # not tracked
│   ├── raw/
│   └── processed/
├── reports/figures/
├── requirements.txt
└── README.md
```

## Methodology

### 01 - Exploratory Data Analysis
Profiles the raw data. About 7.7% of listings are priced at $0, 655 exceed $100k, and `county` is 100% missing. Several predictors are heavily missing (`size` 72%, `cylinders` 42%, `condition` 41%). `log(price)` is roughly symmetric and is the modeling scale. 

### 02 - Feature Engineering
- Recovering missing attributes from listing descriptions was abandoned because descriptions are mostly dealer boilerplate. 
- Distressed listings (salvage, rebuilt, project cars) are filtered out because their prices do not track observable characteristics. 
- The filtered set is ~90% dealer listings, so this is effectively a dealer-inventory model. 

### 03 - Modeling 
- **Split:** Time-ordered 70% train / 15% validation / 15% test by `posting_date`. Rows missing `dist_to_major_metro` (1.1%) are dropped first, leaving 254,924 observations. 
- **Missing categoricals** get an explicit `Unknown` level. 
- **Models:** Mean baseline, OLS (HC3 robust standard errors), Ridge, Lasso, and gradient boosting (`HistGradientBoostingRegressor`). 
- **Diagnostics:** VIF, Breusch-Pagan and RESET tests show heteroskedasticity and nonlinearity. 
- **Interpretation:** OLS coefficient plot, SHAP values, and a dealer-only sensitivity model. 

### 04 - Analysis
- **Mispricing flag:** A log-residual z-score on a $3,000 - $150,000 trimmed range replaces the earlier percentage-gap rule, which was dominated by price-entry errors. 
- **Residual patterns:** Errors are widest for unknown-manufacturer listings, private-party sellers, and older, higher-mileage vehicles. 
- **Pricing band:** An 80% band built from training residual quantiles. 
- **Depreciation schedule** in dollars per year of age and per 10,000 miles. 
- **Worked demo:** Five hypothetical listings with predicted prices and bands. 

## Results

Held-out test set, `log_price` scale:

| Model | Test RMSE | Test MAE | Test R² |
|---|---|---|---|
| Baseline (mean) | 0.7179 | 0.5659 | -0.013 |
| OLS | 0.3955 | 0.2545 | 0.693 |
| Ridge | 0.3954 | 0.2545 | 0.693 |
| Lasso | 0.3951 | 0.2544 | 0.693 |
| **Gradient boosting** | **0.3281** | **0.1979** | **0.788** |

The refit in `04_analysis.ipynb` gives a test $R^2$ of 0.791 (RMSE 0.326), a slight drift from notebook 03. 

## Limitations

- **Asking prices, not transaction prices.**
- **Narrow window:** About one month of data, ~90% dealer listings after filtering. 
- **Band under-coverage:** Test residuals are ~50% wider than training residuals because of the time-ordered split. Calibrating the band on validation residuals is the suggested fix. 
- **No `model` predictor:** It has about 15,141 levels, so within-brand trim differences are invisible to the model. 
- **Sparse predictors:** `size`, `cylinders` and `condition` are only partly populated. 
- **Flags are candidates:** Mispricing flags are statistical candidates, not confirmed errors. 

## Reproducing the Analysis
1. Clone the repository. 
2. Create and activate a virtual environment (Python 3.14 was used). 
3. Install dependencies: 
```bash
pip install -r requirements.txt
```
4. Download `vehicles.csv` from Kaggle into `vehicle_data/raw/`. 
5. Run the notebooks in order, from the `notebooks/` directory:
    `01_eda` -> `02_features` -> `03_modeling` -> `04_analysis`.
    `02_features` writes `vehicle_data/processed/modeling_subset.csv`, which notebooks 03 and 04 read. 

## Use of AI Tools
DeepSeek-V4.1-Flash was used to help brainstorm the project scope, refine the statistical methodology, write and debug Python, and structure proposal and README documents. All output was reviewed and edited by the author. 
