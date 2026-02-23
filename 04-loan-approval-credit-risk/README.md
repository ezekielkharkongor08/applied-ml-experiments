# Loan Approval Credit Risk Classification

Binary credit risk classification (`loan_status`: Approved vs Rejected) with financial ratio engineering, 7-fold cross-validated `GridSearchCV` tuning, and model/schema export (`loan_approval_dataset.csv`).

## Directory Layout

```text
04-loan-approval-credit-risk/
├── data/                                            # Local dataset directory (gitignored)
├── models/                                          # Exported pickle & column schema (gitignored)
└── notebooks/
    └── loan_approval_models.ipynb             # EDA, financial ratios, 4-model CV tuning & export
```

## Getting Started

### 1. Prerequisites
Install project dependencies from the repository root:

```bash
pip install -r ../requirements.txt
```

### 2. Data Setup
Place `loan_approval_dataset.csv` inside `04-loan-approval-credit-risk/data/`.

### 3. Execution
Open and run `04-loan-approval-credit-risk/notebooks/loan_approval_models.ipynb`. Running the final export cells writes `model.pickle` and `columns.json` to `04-loan-approval-credit-risk/models/`.

## Key Findings

* **Dominant Credit Signal:** `cibil_score` shows the strongest positive correlation with loan approval ($r = +77.13\%$), followed by `cibil_income_score` ($r = +33.57\%$) and `emi_income_ratio` ($r = +18.68\%$).
* **Holdout Model Comparison (7-Fold CV):**
  * **Decision Tree:** `100.0%` holdout accuracy (CV $F_1 = 0.9995$)
  * **Random Forest:** `99.76%` holdout accuracy (CV Accuracy $= 0.9994$)
  * **Logistic Regression (ElasticNet / SAGA):** `93.83%` holdout accuracy
  * **Bernoulli Naive Bayes:** `86.09%` holdout accuracy
