# 📉 Company Bankruptcy Prediction — Random Forest (R)

An R-based machine learning notebook that predicts company bankruptcy using a Random Forest classifier, built with the `tidymodels` framework. The pipeline tackles extreme class imbalance with ROSE oversampling, removes outlier-heavy financial features, and evaluates generalization with 10-fold cross-validation before final test-set scoring — prioritizing recall on the minority (bankrupt) class as the primary business objective.

---

## 📁 Dataset Requirements

This notebook requires **one CSV file** at the following path:

| File | Path in notebook | Description |
|------|-----------------|-------------|
| `data.csv` | `../input/company-bankruptcy-prediction/data.csv` | Taiwanese company financial ratios and bankruptcy labels |

> **Source:** [Kaggle — Company Bankruptcy Prediction](https://www.kaggle.com/fedesoriano/company-bankruptcy-prediction)  
> Download `data.csv` and either place it at the relative path above or update the `read.csv()` call in cell 0 to match your local path.

### Dataset at a Glance

| Property | Value |
|---|---|
| Original columns | 96 financial ratio features + 1 binary target (`Bankrupt.`) |
| Target classes | `NO` (solvent) / `YES` (bankrupt) |
| Class imbalance | Heavily skewed — bankruptcies are rare events |
| Feature type | Continuous financial ratios (ROA, margins, liquidity, leverage, growth rates) |

---

## 🛠️ Dependencies

This notebook runs in **R**, not Python. Install the required packages from CRAN:

```r
install.packages(c("tidyverse", "tidymodels", "psych", "ROSE", "randomForest"))
```

| Package | Version (recommended) | Purpose |
|---|---|---|
| `tidyverse` | ≥ 1.3.0 | Data manipulation and `ggplot2` visualization |
| `tidymodels` | ≥ 0.1.3 | Unified ML framework: recipes, splits, workflows, metrics |
| `psych` | ≥ 2.0 | `multi.hist()` for multi-panel histogram EDA |
| `ROSE` | ≥ 0.0-3 | Random Over-Sampling Examples for class balancing |
| `randomForest` | ≥ 4.6 | Backend engine for `rand_forest()` in tidymodels |

**R version:** 4.0+

### Running the Notebook

```bash
# Option 1 — Jupyter with an R kernel (IRkernel)
install.packages("IRkernel")
IRkernel::installspec()
jupyter notebook bankruptcy-prediction.ipynb

# Option 2 — RStudio (recommended for R workflows)
# Open the .ipynb or convert to .Rmd:
# rmarkdown::convert_ipynb("bankruptcy-prediction.ipynb")

# Option 3 — VS Code with R extension + Jupyter support
```

---

## 🔄 Pipeline Overview

```
Load CSV → Identify & Remove Binary Cols → EDA & Outlier Detection →
Remove Abnormal Features → Manual Feature Selection → Split →
Recipe (corr filter + center + scale) → ROSE Balancing →
10-Fold CV Validation → Test Loop (10 runs) → Metrics + ROC
```

1. **Load** `data.csv`; identify integer (binary) columns: `Bankrupt.`, `Liability.Assets.Flag`, `Net.Income.Flag`
2. **Encode** `Bankrupt.` as a factor (`NO` / `YES`); drop all integer columns from features
3. **EDA** — `multi.hist()` on all numeric features to spot skewed distributions and extreme outliers
4. **Remove abnormal features** — drop columns with mean > 10⁸ (astronomically scaled, likely erroneous); filter rows where remaining high-mean columns exceed value of 10
5. **Manual feature selection** — hand-pick 13 interpretable financial features from the cleaned dataset
6. **Initial split** — 70% train / 30% test via `initial_split(0.7)`
7. **Recipe** — remove highly correlated predictors (`step_corr`), center and scale all features
8. **ROSE** — apply Random Over-Sampling to training data to balance bankrupt vs. solvent classes
9. **10-fold cross-validation** — validate Random Forest on balanced training folds; compute accuracy and Cohen's Kappa per fold
10. **Test loop** — run Random Forest fit + predict 10 times (due to randomness in RF); collect accuracy, precision, recall, F1, and bankruptcy-specific recall; compute mean bankruptcy recall
11. **ROC curve** — compute AUC on final test predictions

---

## 🎯 Selected Features (13)

| Feature | Financial Meaning |
|---|---|
| `Bankrupt.` | Target — company went bankrupt (YES/NO) |
| `ROA.B..before.interest.and.depreciation.after.tax` | Return on assets — profitability signal |
| `Operating.Gross.Margin` | Core business profitability |
| `Net.Value.Per.Share..A.` | Book value per share |
| `Realized.Sales.Gross.Profit.Growth.Rate` | Revenue growth quality |
| `Total.Asset.Growth.Rate` | Asset expansion rate |
| `Net.Value.Growth.Rate` | Equity growth |
| `Quick.Ratio` | Short-term liquidity (excl. inventory) |
| `Debt.ratio..` | Leverage — proportion of assets financed by debt |
| `Revenue.per.person` | Operational efficiency |
| `Long.term.Liability.to.Current.Assets` | Long-term solvency pressure |
| `Total.income.Total.expense` | Income coverage of expenses |
| `Liability.to.Equity` | Capital structure risk |
| `Equity.to.Liability` | Inverse leverage measure |

---

## 📊 Results

### 10-Fold Cross-Validation (Random Forest on ROSE-balanced training data)

| Fold | Accuracy | Kappa |
|---|---|---|
| Fold01 | 83.18% | 0.663 |
| Fold02 | 82.95% | 0.661 |
| Fold03 | 81.14% | 0.625 |
| Fold04 | 81.36% | 0.630 |
| Fold05 | 78.86% | 0.581 |
| Fold06 | 82.73% | 0.650 |
| Fold07 | 82.05% | 0.641 |
| Fold08 | 82.92% | 0.637 |
| Fold09 | 80.18% | — |
| Fold10 | 80.41% | — |
| **Mean** | **~81.6%** | **~0.635** |

Cohen's Kappa > 0.6 across folds indicates substantial agreement — meaningful signal above chance despite the difficult class imbalance.

---

### Final Test Set Performance (averaged over 10 runs)

| Metric | Value |
|---|---|
| Overall Accuracy | ~66–67% |
| Precision (bankrupt) | **~0.996** |
| Recall (bankrupt) | ~0.658 |
| F1-Score | ~0.793 |
| **Mean Bankruptcy Recall** | **92.1%** |
| AUC (ROC) | **0.787** |

### Interpreting the Results

**Overall accuracy (~67%) is intentionally low** — this is the correct tradeoff given the business objective. The model is tuned to maximize recall on the bankrupt class (companies that *do* go bankrupt), not overall correctness.

- **Precision of ~0.996** means nearly every company the model flags as bankrupt truly is bankrupt — virtually no false alarms
- **Mean bankruptcy recall of 92.1%** means the model correctly identifies ~92% of companies that will go bankrupt across 10 test runs — the primary clinical goal
- **AUC of 0.787** confirms solid discriminative ability beyond a naive baseline
- The apparent paradox (67% accuracy but 92% bankruptcy recall) is explained by the class imbalance: the model deliberately misclassifies some solvent companies as bankrupt in order to catch nearly all true bankruptcies — a rational tradeoff for an investor who fears missing a bankruptcy far more than avoiding a false alarm

---

## 📂 File Structure

```
project/
│
├── bankruptcy-prediction.ipynb                       # Main R notebook
├── ../input/company-bankruptcy-prediction/
│   └── data.csv                                      # Raw dataset (Kaggle path)
└── README.md
```

> To run locally, update the `read.csv()` path in cell 0 to point to wherever you saved `data.csv`.

---

## 📌 Notes

- **ROSE vs. SMOTE:** This notebook uses ROSE (Random Over-Sampling Examples) rather than SMOTE. ROSE generates synthetic samples by drawing from kernel-density estimates around minority points, which can produce more diverse synthetic observations than SMOTE's linear interpolation — beneficial for very small minority classes.
- **ROSE is applied after the recipe** (centering/scaling) but from the training split only — this is the correct order, avoiding data leakage into the test set.
- **10 repeated test runs** are used to account for Random Forest's internal randomness (bootstrap sampling). Averaging over runs gives more stable metric estimates than a single evaluation.
- **`Liability.Assets.Flag` and `Net.Income.Flag`** are identified as binary integers and removed from features rather than factorized — a deliberate choice noted in the notebook after initial experimentation showed this improved results.
- The outlier removal strategy (filter columns with mean > 10⁸, then filter rows exceeding value 10 in remaining high-mean columns) is a pragmatic heuristic for this dataset; a more robust approach would use IQR-based clipping per feature.
