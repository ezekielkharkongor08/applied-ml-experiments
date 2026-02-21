# California Housing Valuation & Feature Engineering

Regression study predicting California census block-group median house values (`housing.csv`), comparing target transformations, regularized linear models, and gradient-boosted ensembles.

## Directory Layout

```text
03-california-housing-valuation/
├── data/                                        # Local dataset directory (gitignored)
└── notebooks/
    ├── housing_log_regression.ipynb         # IQR filtering, log_mhv target, GridSearchCV RF & XGBoost
    ├── housing_features.ipynb               # Spatial-income interactions, Ridge/Lasso CV, GB vs RF
    └── housing_xgboost.ipynb                # Log-feature transforms & residual error diagnostics
```

## Getting Started

### 1. Prerequisites
Install project dependencies from the repository root:

```bash
pip install -r ../requirements.txt
```

### 2. Data Setup
Place `housing.csv` (California Housing dataset) inside `03-california-housing-valuation/data/`.

### 3. Execution Order
Run the notebooks in sequence from `03-california-housing-valuation/notebooks/`:
1. `housing_log_regression.ipynb`
2. `housing_features.ipynb`
3. `housing_xgboost.ipynb`

## Engineering Highlights & Results

* **Skew & Rare-Category Handling:** Log-transforming `median_house_value` (`log_mhv`) stabilizes variance across high-income coastal blocks, while dropping the ultra-rare `ISLAND` dummy prevents high-variance linear coefficients.
* **Domain Feature Engineering:** Constructs `room_per_household`, `bedrooms_per_room`, `population_per_household`, normalized latitude/longitude interactions (`income_lat`, `income_long`), and `age_income_interaction`.
* **Leakage-Free Model Comparison:** All scaling and `GridSearchCV` sweeps run strictly inside `Pipeline` objects fit on `X_train`. On `log_mhv`, tuned `XGBRegressor` achieves **$R^2 = 0.8387$** ($\text{RMSE} = 0.21$, $\text{MAE} = 0.15$) compared to tuned `RandomForestRegressor` ($R^2 = 0.8199$) and `LinearRegression` / `Ridge` ($R^2 = 0.6740$).
