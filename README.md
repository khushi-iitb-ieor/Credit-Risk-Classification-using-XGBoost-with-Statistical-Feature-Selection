# Credit Risk Multiclass Classification

A machine-learning project that assigns each loan applicant to one of four priority classes (**P1, P2, P3, P4**) by combining **external credit-bureau (CIBIL) data** with **internal bank data**.

## Overview

Lenders need a fast and consistent way to rank applicants by risk. This project merges two datasets on `PROSPECTID`, cleans and selects features with statistical tests, and compares tree-based classifiers. The best model is XGBoost, at about 0.77 to 0.78 accuracy on a held-out test set.

- **CIBIL (external) data:** how a customer behaves across all lenders (delinquency history, enquiries, credit score, income, age, education, and so on).
- **Internal bank data:** how the customer behaves with this specific bank (trade lines, active and closed accounts, missed payments, product mix).

## Dataset

| File | Rows × Columns | Description |
|---|---|---|
| `Internal_BOB_Dataset_Internal.xlsx` | 51,336 × 26 | Internal trade-line and account features |
| `Cibil_data_set.xlsx` | 51,336 × 62 | Bureau features plus the target `Approved_Flag` |
| `Features_Target_Description.xlsx` | 93 rows | Data dictionary for every feature and the target |

After cleaning and an inner join: **42,064 rows × 79 columns**.

**Target (`Approved_Flag`) distribution**

| Class | Count | Share |
|---|---|---|
| P2 | 25,452 | 60.5% |
| P3 | 6,440 | 15.3% |
| P4 | 5,264 | 12.5% |
| P1 | 4,908 | 11.7% |

The classes are imbalanced: always predicting P2 would give about 60% accuracy.

## Workflow

1. **Load and copy** both datasets.
2. **Handle missing values.** Missing data is stored as `-99999`, so `isna()` reports zero missing values.
   - Internal data: 40 rows with `-99999` were dropped.
   - CIBIL data: 8 columns with more than 10,000 `-99999` values were dropped, then rows with `-99999` in the remaining columns were dropped (42,066 rows kept).
3. **Merge** with an inner join on `PROSPECTID`.
4. **Feature selection**
   - Categorical features: chi-square test of independence against the target (all 5 kept).
   - Numeric features: Variance Inflation Factor (threshold 6) reduced 72 features to 39, then one-way ANOVA reduced them to 37.
5. **Encoding**
   - `EDUCATION`: ordinal mapping (SSC 1, 12TH 2, GRADUATE / UNDER GRADUATE / PROFESSIONAL 3, POST-GRADUATE 4, OTHERS 1).
   - `MARITALSTATUS`, `GENDER`, `last_prod_enq2`, `first_prod_enq2`: one-hot encoding (54 model features in total).
6. **Modelling:** 80/20 train-test split (`random_state=42`), comparing Random Forest, XGBoost and Decision Tree.
7. **Tuning:** grid search over 720 XGBoost parameter combinations.
8. **Scoring unseen data:** predictions for a 100-row unseen file.

## Results

| Model | Test accuracy |
|---|---|
| Decision Tree (`max_depth=20`, `min_samples_split=10`) | 0.71 |
| Random Forest (200 trees) | 0.764 |
| XGBoost (default) | about 0.78 |
| XGBoost (grid search, reported best) | 0.768 |

Per-class results for XGBoost (precision / recall / F1):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| P1 | 0.82 | 0.76 | 0.79 |
| P2 | 0.82 | 0.91 | 0.87 |
| P3 | 0.47 | 0.29 | 0.36 |
| P4 | 0.73 | 0.74 | 0.74 |

Weighted averages for the final model on 8,413 test rows: precision 0.75, recall 0.77, F1 0.75.

**Key takeaway:** overall accuracy hides weak performance on the minority class P3, so per-class metrics matter more than accuracy here.

## Limitations and next steps

- Use a stratified split and stratified cross-validation, since the target is imbalanced.
- Improve P3 recall with class or sample weights, resampling, or per-class thresholds.
- Treat `-99999` as informative: replace it with `NaN` plus an indicator flag instead of dropping 8 columns, since it can mean "never delinquent" or "no product".
- Tune with `GridSearchCV` or Optuna with cross-validation, and widen the search grid (the best values sit at the edge of the current grid).
- Remove the in-place scaling (tree models do not need it) or save the fitted scalers, so unseen data is processed identically to training data.
- Package preprocessing and the model in one saved `Pipeline`.
- Add explainability (SHAP) and a fairness check on sensitive attributes such as gender and marital status.
- Confirm the meaning of the P1 to P4 labels and the `OTHERS` education category with the business.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, statsmodels (VIF), SciPy (chi-square, ANOVA), Matplotlib, Jupyter / Google Colab.
