# 🏠 House Price Prediction — Regression with Supervised Learning

An end-to-end supervised learning regression pipeline built on the **Ames Housing Dataset** to predict residential `SalePrice` (USD). Designed around a PropTech valuation use case (similar to NoBroker or MagicBricks), this project covers exploratory data analysis, data-driven preprocessing, feature engineering, regularised linear models, tree-based ensembles, hyperparameter tuning, residual diagnostics, SHAP explainability, and serialized pipeline deployment.

---

## 📁 Project Structure

```text
Supervised_Learning_Practical/
├── Dataset/
│   ├── train.csv                       # Training dataset (1,460 rows, 79 features + Id & SalePrice)
│   ├── test.csv                        # Kaggle test features
│   └── data_description.txt            # Feature dictionary
├── HousePrice_SupervisedLearning.ipynb # Fully executed notebook (Steps 1–8)
├── house_price_model.pkl               # Saved sklearn Pipeline (ColumnTransformer + Tuned XGBoost)
├── summary_report.md                   # Concise 1-page technical & business report
├── requirements.txt                    # Pinned Python dependencies
└── README.md                           # Project overview, methodology & usage guide
```

---

## 🔗 Dataset

- **Source:** [House Prices: Advanced Regression Techniques (Kaggle)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
- **Training Records:** `1,460` rows (`1,458` after removing 2 extreme outliers) | `79` raw features (`38` numerical including `Id`/`SalePrice`, `43` categorical)
- **Target Variable:** `SalePrice` (continuous, USD) — modeled on `log1p(SalePrice)` (reducing skewness from `1.88` to `0.12`) and evaluated on the original USD scale via `expm1()`.

---

## 🛠️ Methodology & Data-Driven Pipeline

1. **Exploratory Data Analysis (EDA):**
   - Verified target normality via histograms and Q-Q plots before and after `log1p`.
   - Identified top correlated features (`OverallQual`, `GrLivArea`, `TotalBsmtSF`, `GarageCars`), priciest neighborhoods (`NridgHt` median `\$315,000`, `NoRidge` mean `\$335,295`), and 2 extreme `Edwards` outliers (`GrLivArea > 4,000` sq ft sold under `\$300,000`).
2. **Missing Value & Outlier Handling:**
   - Dropped 4 columns with `>80%` missing values (`PoolQC`, `MiscFeature`, `Alley`, `Fence`).
   - Imputed structural `NaN`s with `'None'` (categorical) or `0` (numerical), handled the single `TotalBsmtSF > 0` row missing `BsmtExposure`/`BsmtFinType2` with mode, and filled `LotFrontage` with median and `Electrical` with mode.
   - Removed the 2 high-leverage `Edwards` outliers to prevent distortion of linear slopes.
3. **Feature Engineering:**
   - Created `TotalSF` (`TotalBsmtSF + 1stFlrSF + 2ndFlrSF`), `HouseAge` (`YrSold - YearBuilt`), `RemodAge` (`YrSold - YearRemodAdd`), `HasGarage`, and `HasPool`.
   - Dropped `YearBuilt` and `YearRemodAdd` after creating age features to avoid exact linear collinearity in OLS.
4. **Leakage-Free `ColumnTransformer` (fit on 80% train split, `random_state=42`):**
   - **Ordinal Encoding:** Quality/condition scales (`None → 0` through `Ex → 5`).
   - **One-Hot Encoding (`drop='first'`):** Low-cardinality nominal features (`<= 10` unique values).
   - **Target Encoding (`TargetEncoder`):** High-cardinality nominal features (`Neighborhood`, `Exterior1st`, `Exterior2nd`).
   - **Skewness & Scaling:** `log1p` + `StandardScaler` for numerical features with skewness `> 0.75`; `StandardScaler` for remaining continuous features.

---

## 📊 Model Comparison (Test Set — Original USD Scale)

| Model | RMSE (USD) | MAE (USD) | R² | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **XGBoost (Tuned)** | **$19,731.28** | **$14,086.83** | **0.9295** | Best overall (`RandomizedSearchCV`: `n_estimators=300`, `max_depth=3`, `learning_rate=0.03`) |
| Lasso Regression | $19,823.50 | $14,333.74 | 0.9289 | `alpha=0.001`; zeroed out 108/167 features; 5-Fold CV RMSE `$22,573.71` (`0.1165 ± 0.0125` log) |
| Ridge Regression | $19,873.63 | $14,240.01 | 0.9285 | `alpha=10.0` |
| XGBoost (Default) | $20,165.79 | $14,095.52 | 0.9264 | `n_estimators=500`, `max_depth=4`, `learning_rate=0.05` |
| Linear Regression (Baseline) | $22,022.48 | $15,281.49 | 0.9122 | Unregularised OLS baseline |
| Random Forest | $22,272.56 | $15,603.12 | 0.9102 | `n_estimators=200`, `max_depth=10` |

### 🔍 Top 5 Predictive Features (Tuned XGBoost)
1. `OverallQual` — Overall material and finish quality
2. `TotalSF` — Total usable square footage (basement + 1st + 2nd floor)
3. `GarageCars` — Garage capacity in cars
4. `Neighborhood` — Location within Ames
5. `KitchenQual` — Kitchen finish quality

---

## 🎥 Video Walkthrough
https://drive.google.com/file/d/1ZceGmiLZ7SVKP0iJnBaOXuRTepW-KAb4/view?usp=sharing
