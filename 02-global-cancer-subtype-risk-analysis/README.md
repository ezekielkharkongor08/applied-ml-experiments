# Global Cancer Subtype & Epidemiological Risk Analysis

Investigation of multi-class and one-vs-rest cancer subtype classification (`Cancer_Type`) and epidemiological outcome regression (`Mortality`, `Prevalence`) across 160,000 records (`global_cancer_predictions.csv`).

## Directory Layout

```text
02-global-cancer-subtype-risk-analysis/
├── data/                                                  # Local dataset directory (gitignored)
├── models/                                                # Saved model artifacts (gitignored)
└── notebooks/
    ├── cancer_eda_clustering.ipynb         # Feature engineering, K-Means audit, Chi-square test
    ├── smote_anova_study.ipynb             # Balanced RF, SMOTE, SMOTEENN, SMOTETomek, ANOVA
    ├── mortality_regression.ipynb          # Pre/post SMOTE comparison + Mortality/Prevalence regression
    ├── rf_tuning.ipynb                     # 5-fold RandomizedSearchCV (n_iter=24) pipeline
    └── binary_subtypes/
        ├── brain_cancer.ipynb
        ├── breast_cancer.ipynb
        ├── lung_cancer.ipynb
        ├── skin_cancer.ipynb
        └── wilms_tumor.ipynb
```

## Getting Started

### 1. Prerequisites
Install project dependencies from the repository root:

```bash
pip install -r ../requirements.txt
```

### 2. Data Setup
Place `global_cancer_predictions.csv` inside `02-global-cancer-subtype-risk-analysis/data/`. Raw CSV files and `.joblib` artifacts are excluded by `.gitignore`.

### 3. Execution Order
Run `cancer_eda_clustering.ipynb`, `smote_anova_study.ipynb`, `mortality_regression.ipynb`, and `rf_tuning.ipynb` inside `02-global-cancer-subtype-risk-analysis/notebooks/`, followed by any binary subtype notebook inside `binary_subtypes/`.

## Methodology & Statistical Findings

* **Statistical Signal Audit:** `cancer_eda_clustering.ipynb` tests feature-to-target dependence via `pointbiserialr` (max $|r| = 0.0079$ for `Life_Expectancy`) and K-Means clustering (`k=5`) with a Chi-square contingency test ($\chi^2 = 33.68, p = 0.5793$), showing that features are statistically independent of `Cancer_Type`.
* **Accuracy Paradox Under One-vs-Rest Splits:** Across 10 balanced cancer classes (~10% each), binary one-vs-rest targets have a 90:10 split. Unresampled models reach `90.07%` accuracy while scoring `0.00` F1 on the minority positive class.
* **Resampling & Feature Selection:** `smote_anova_study.ipynb` and `binary_subtypes/` compare `SMOTE`, `SMOTEENN`, `SMOTETomek`, and ANOVA `SelectKBest` ($k \in \{5, 10, 20\}$) across `RandomForestClassifier`, `LogisticRegression`, and `KNeighborsClassifier`.
* **Leakage-Free Tuning:** `rf_tuning.ipynb` wraps imputation, scaling, one-hot encoding, SMOTE/RandomOverSampler, and `RandomForestClassifier` inside an `imblearn.pipeline.Pipeline` during 5-fold `StratifiedKFold` `RandomizedSearchCV`, saving `best_cancer_type_model.joblib` to `../models/`.
