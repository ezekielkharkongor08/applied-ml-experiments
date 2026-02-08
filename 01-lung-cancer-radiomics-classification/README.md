# Lung Cancer Radiomics & Clinical Survival Classification

Machine learning case studies covering **binary lung cancer presence classification** (`cancer_presence`), **5-class subtype classification** (`cancer_subtype`), and **clinical survival preprocessing** (`survived`) using CT/PET radiomic descriptors, biomarkers, and patient history.

## Directory Layout

```text
01-lung-cancer-radiomics-classification/
├── data/                                      # Local datasets (gitignored)
├── outputs/
│   └── cancer_subtype_correlations.csv        # Computed feature-subtype correlations
└── notebooks/
    ├── lung_cancer_baseline.ipynb          # Consistency checks, radiomics FE, RF / XGBoost / BalancedRF
    ├── pca_chi2_smote.ipynb                # Original vs Chi-Square vs PCA + SMOTE comparison
    ├── subtype_classification.ipynb        # 5-class vs 4-class subtype modeling & correlation table
    └── survival_eda.ipynb                  # 890k-row clinical cohort encoding & correlation heatmap
```

## Getting Started

### 1. Prerequisites
Install dependencies from the repository root:

```bash
pip install -r ../requirements.txt
```

### 2. Data Setup
Raw CSV datasets are excluded from version control via `.gitignore`. Place the following files in `01-lung-cancer-radiomics-classification/data/` before running the notebooks:

| File | Used By | Target / Scope |
| :--- | :--- | :--- |
| `lung_cancer.csv` | Notebooks `01`, `02`, `03` | `cancer_presence`, `cancer_subtype` |
| `Lung Cancer.csv` | Notebook `04` | `survived` (890,000 clinical records) |

### 3. Execution Order
Launch Jupyter from `01-lung-cancer-radiomics-classification/notebooks/` and run sequentially:
1. `lung_cancer_baseline.ipynb`
2. `pca_chi2_smote.ipynb`
3. `subtype_classification.ipynb`
4. `survival_eda.ipynb`

## Methodology & Key Takeaways

* **Label Consistency Validation:** Enforces alignment between `cancer_presence`, `cancer_subtype`, and `cancer_stage` before modeling (retaining 91,989 consistent records).
* **Outlier & Skew Handling:** Applies IQR and Z-score filtering across continuous radiomic and biomarker columns (`nodule_size_mm`, `HU_mean`, `HU_std`, `GLCM_contrast`, `PET_SUVmax`, `PET_SUVmean`, `PD-L1_expression_level`, `tumor_mutational_burden`), plus a shifted `log` transform on `HU_mean`.
* **Radiomic Feature Engineering:** Derives spherical nodule volume, sphericity, size-to-volume ratio, PET SUV heterogeneity (`PET_SUVmax - PET_SUVmean`), SUV ratio, and imaging-metabolism interaction terms (`nodule_size_mm * PET_SUVmax`).
* **Imbalance & Dimensionality Experiments:** Evaluates `RandomForestClassifier`, `XGBClassifier`, `BalancedRandomForestClassifier`, `LogisticRegression`, `KNN`, and `DecisionTreeClassifier` across Original, Chi-Square (`k=8`), PCA (`n_components=8`), and `SMOTE` configurations.
* **Clinical Cohort Collinearity:** Correlation heatmap across the 890,000-row clinical dataset reveals strong correlation between `bmi` and `cholesterol_level` ($r \approx 0.75$).
