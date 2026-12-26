<p align="center">
  <img src="./assets/repo_banner.svg" alt="Applied Machine Learning Experiments Banner" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.4+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/XGBoost-2.0+-189AB4?style=for-the-badge" alt="XGBoost"/>
  <img src="https://img.shields.io/badge/imbalanced--learn-SMOTE%20%7C%20SMOTEENN-6366F1?style=for-the-badge" alt="imbalanced-learn"/>
  <img src="https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter"/>
</p>

---

## Project Gist

**Applied Machine Learning Experiments** is a structured collection of four end-to-end tabular machine learning case studies spanning **clinical oncology**, **epidemiological risk auditing**, **real estate valuation**, and **credit risk classification**.

Each folder is organized as a standalone, reproducible project with its own documentation, clean relative data paths (`../data/`), domain-specific feature engineering, cross-validated hyperparameter search (`GridSearchCV` / `RandomizedSearchCV`), and imbalance-aware model evaluation.

---

## Repository Navigation

| # | Case Study | Problem Scope | Dataset | Key Experiments | Documentation |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **01** | **Lung Cancer Radiomics & Clinical Survival** | Binary Presence, 5-Class Subtype & Survival Cohort | `lung_cancer.csv` (91.9k) & `Lung Cancer.csv` (890k) | CT/PET radiomics FE, Chi-Square vs PCA, `BalancedRandomForest`, SMOTE | [Folder README](./01-lung-cancer-radiomics-classification/README.md) |
| **02** | **Global Cancer Subtype & Risk Analysis** | 10-Class, One-vs-Rest & Statistical Audit | `global_cancer_predictions.csv` (160k) | Point-biserial & $\chi^2$ signal audit, K-Means clustering, SMOTE/SMOTEENN, `RandomizedSearchCV` | [Folder README](./02-global-cancer-subtype-risk-analysis/README.md) |
| **03** | **California Housing Valuation** | Continuous Regression | `housing.csv` (20.6k) | `log1p` skew correction, household & spatial-income features, Ridge/Lasso/RF/XGBoost | [Folder README](./03-california-housing-valuation/README.md) |
| **04** | **Loan Approval Credit Risk** | Binary Classification | `loan_approval_dataset.csv` | Financial ratio engineering, 7-fold `GridSearchCV` (4 models), model/schema export | [Folder README](./04-loan-approval-credit-risk/README.md) |

---

## Cross-Project Benchmark Overview

<p align="center">
  <img src="./assets/portfolio_benchmark_overview.svg" alt="Cross-Project Observed Model Benchmarks" width="100%"/>
</p>

---

## End-to-End Modeling Workflow

```mermaid
flowchart LR
    A["Raw Tabular / Clinical CSV"] --> B["Consistency & IQR / Z-Score Filtering"]
    B --> C["Domain Feature Engineering"]
    C --> D["Stratified / Holdout Split"]
    D --> E["Scaling & Encoding (StandardScaler / OHE)"]
    E --> F["Resampling & Selection (SMOTE / SMOTEENN / PCA / ANOVA)"]
    F --> G["Cross-Validated Tuning (RF / XGBoost / Linear / NB)"]
    G --> H["Metrics, Residual Diagnostics & Model Export"]
```

---

## Case Study Visual Showcase

### 01. Lung Cancer Radiomics & Clinical Survival
* **Directory:** [`01-lung-cancer-radiomics-classification/`](./01-lung-cancer-radiomics-classification/README.md)
* **Notebooks:**
  * [`lung_cancer_baseline.ipynb`](./01-lung-cancer-radiomics-classification/notebooks/lung_cancer_baseline.ipynb)
  * [`pca_chi2_smote.ipynb`](./01-lung-cancer-radiomics-classification/notebooks/pca_chi2_smote.ipynb)
  * [`subtype_classification.ipynb`](./01-lung-cancer-radiomics-classification/notebooks/subtype_classification.ipynb)
  * [`survival_eda.ipynb`](./01-lung-cancer-radiomics-classification/notebooks/survival_eda.ipynb)
* **Highlights:** Validates label alignment across `cancer_presence`, `cancer_subtype`, and `cancer_stage`, engineers CT/PET radiomic interaction terms, benchmarks Chi-Square (`k=8`) vs PCA (`n=8`) vs SMOTE, and exports subtype feature correlations ([`cancer_subtype_correlations.csv`](./01-lung-cancer-radiomics-classification/outputs/cancer_subtype_correlations.csv)).

| Subtype Distribution | Feature Reduction Benchmark | Clinical Cohort Correlation Matrix |
| :---: | :---: | :---: |
| <img src="./assets/lung_subtype_distribution.png" alt="Lung Cancer Subtype Distribution" width="100%"/> | <img src="./assets/lung_feature_reduction_comparison.png" alt="Feature Reduction Comparison" width="100%"/> | <img src="./assets/clinical_survival_correlation_heatmap.png" alt="Clinical Survival Heatmap" width="100%"/> |

---

### 02. Global Cancer Subtype & Risk Analysis
* **Directory:** [`02-global-cancer-subtype-risk-analysis/`](./02-global-cancer-subtype-risk-analysis/README.md)
* **Notebooks:**
  * [`cancer_eda_clustering.ipynb`](./02-global-cancer-subtype-risk-analysis/notebooks/cancer_eda_clustering.ipynb)
  * [`smote_anova_study.ipynb`](./02-global-cancer-subtype-risk-analysis/notebooks/smote_anova_study.ipynb)
  * [`mortality_regression.ipynb`](./02-global-cancer-subtype-risk-analysis/notebooks/mortality_regression.ipynb)
  * [`rf_tuning.ipynb`](./02-global-cancer-subtype-risk-analysis/notebooks/rf_tuning.ipynb)
  * [`binary_subtypes/`](./02-global-cancer-subtype-risk-analysis/notebooks/binary_subtypes/) (`brain_cancer`, `breast_cancer`, `lung_cancer`, `skin_cancer`, `wilms_tumor`)
* **Highlights:** Demonstrates statistical signal auditing (K-Means + $\chi^2$ test $p = 0.5793$, point-biserial $|r| \le 0.0079$) and exposes the accuracy paradox in 90:10 one-vs-rest splits (`90.07%` accuracy vs `0.00` minority F1) across `SMOTE`, `SMOTEENN`, `SMOTETomek`, and ANOVA `SelectKBest`.

| K-Means Phenotyping & Multiclass Confusion Matrix | One-vs-Rest Accuracy vs F1 Across RF, LR & KNN |
| :---: | :---: |
| <img src="./assets/global_cancer_cluster_analysis.png" alt="Cluster Analysis" width="100%"/> | <img src="./assets/global_cancer_ovr_accuracy_vs_f1.png" alt="OvR Accuracy vs F1" width="100%"/> |

---

### 03. California Housing Valuation
* **Directory:** [`03-california-housing-valuation/`](./03-california-housing-valuation/README.md)
* **Notebooks:**
  * [`housing_log_regression.ipynb`](./03-california-housing-valuation/notebooks/housing_log_regression.ipynb)
  * [`housing_features.ipynb`](./03-california-housing-valuation/notebooks/housing_features.ipynb)
  * [`housing_xgboost.ipynb`](./03-california-housing-valuation/notebooks/housing_xgboost.ipynb)
* **Highlights:** Applies IQR outlier filtering and `log(median_house_value)` transformation, engineers household density and spatial-income interactions (`room_per_household`, `income_lat`, `income_long`), and benchmarks Linear, Ridge, Lasso, ElasticNet, Gradient Boosting, Random Forest ($R^2 = 0.8199$), and tuned XGBoost (**$R^2 = 0.8387$**).

| Median Income vs House Value | Holdout Model R2 Comparison | XGBoost Residual Diagnostics |
| :---: | :---: | :---: |
| <img src="./assets/housing_income_vs_value.png" alt="Median Income vs House Value" width="100%"/> | <img src="./assets/housing_model_r2_comparison.png" alt="Housing R2 Comparison" width="100%"/> | <img src="./assets/housing_residuals_xgb.png" alt="XGBoost Residual Plot" width="100%"/> |

---

### 04. Loan Approval Credit Risk
* **Directory:** [`04-loan-approval-credit-risk/`](./04-loan-approval-credit-risk/README.md)
* **Notebooks:**
  * [`loan_approval_models.ipynb`](./04-loan-approval-credit-risk/notebooks/loan_approval_models.ipynb)
* **Highlights:** Engineers `total_assets`, `loan_income_ratio`, `emi_income_ratio`, and `cibil_income_score`, evaluates 4 classifiers with 7-fold `GridSearchCV` (Decision Tree `100.0%`, Random Forest `99.76%`, Logistic Regression `93.83%`, Bernoulli NB `86.09%`), and exports `model.pickle` alongside `columns.json`.

| Target Feature Correlations | Classifier Accuracy Comparison | Random Forest Confusion Matrix |
| :---: | :---: | :---: |
| <img src="./assets/loan_feature_correlations.png" alt="Loan Feature Correlations" width="100%"/> | <img src="./assets/loan_model_accuracy_comparison.png" alt="Loan Model Accuracy Comparison" width="100%"/> | <img src="./assets/loan_confusion_matrix_rf.png" alt="Random Forest Confusion Matrix" width="100%"/> |

---

## Quickstart

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/ezekielkharkongor08/applied-ml-experiments.git
cd applied-ml-experiments
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Place Datasets Locally
Raw `.csv` datasets and serialized model binaries are excluded via [`.gitignore`](./.gitignore). Place each dataset inside the corresponding folder's `data/` directory before executing:

| Folder | Expected Dataset(s) in `data/` |
| :--- | :--- |
| `01-lung-cancer-radiomics-classification/data/` | `lung_cancer.csv`, `Lung Cancer.csv` |
| `02-global-cancer-subtype-risk-analysis/data/` | `global_cancer_predictions.csv` |
| `03-california-housing-valuation/data/` | `housing.csv` |
| `04-loan-approval-credit-risk/data/` | `loan_approval_dataset.csv` |

### 3. Run Notebooks

```bash
jupyter lab
```
