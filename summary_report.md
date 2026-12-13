# House Price Prediction — Summary Report

## 1. Business Problem & Dataset
For a PropTech platform such as NoBroker or MagicBricks, accurate automated property valuation helps buyers avoid overpaying and enables sellers to price listings competitively. In this project, I built an end-to-end supervised regression pipeline using the **Ames Housing Dataset** (`Dataset/train.csv`, 1,460 records, 79 features) to predict residential `SalePrice` in USD.

## 2. Preprocessing & Feature Engineering
Every preprocessing decision was guided by exploratory inspection of `train.csv`:
- **Missing Values:** Four columns with >80% missingness (`PoolQC` 99.5%, `MiscFeature` 96.3%, `Alley` 93.8%, `Fence` 80.8%) were dropped. Structural `NaN`s in basement, garage, fireplace, and masonry veneer columns were imputed with `'None'` (categorical) or `0` (numerical), while true missing values (`LotFrontage` median, `Electrical` mode, and the single `TotalBsmtSF > 0` row missing `BsmtExposure`/`BsmtFinType2`) were imputed appropriately.
- **Outlier Removal:** Two extreme high-leverage points in `Edwards` (`GrLivArea > 4,000` sq ft sold below `$300,000`) were removed so they would not distort linear slopes.
- **Feature Engineering:** Created `TotalSF` (`TotalBsmtSF + 1stFlrSF + 2ndFlrSF`), `HouseAge` (`YrSold - YearBuilt`), `RemodAge` (`YrSold - YearRemodAdd`), `HasGarage`, and `HasPool`. `YearBuilt` and `YearRemodAdd` were dropped afterwards to avoid exact collinearity in OLS.
- **Leakage-Free Pipeline:** After applying `log1p(SalePrice)` (reducing target skew from `1.88` to `0.12`) and an 80/20 split (`random_state=42`), a `ColumnTransformer` applied ordinal encoding to quality scales, one-hot encoding (`drop='first'`) to low-cardinality nominals (`<=10` categories), `TargetEncoder` to high-cardinality nominals (`Neighborhood`, `Exterior1st`, `Exterior2nd`), and `log1p` + `StandardScaler` to numerical features with skewness `>0.75`.

## 3. Best Performing Model
**Tuned XGBoost** (`n_estimators=300`, `max_depth=3`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.6`, `reg_lambda=0.5`) achieved the best test performance with **RMSE = $19,731.28**, **MAE = $14,086.83**, and **R² = 0.9295**, outperforming `Lasso Regression` (`RMSE = $19,823.50`, `R² = 0.9289`), `Ridge Regression` (`RMSE = $19,873.63`, `R² = 0.9285`), `Linear Regression` (`RMSE = $22,022.48`, `R² = 0.9122`), and `Random Forest` (`RMSE = $22,272.56`, `R² = 0.9102`). Shallow boosted trees captured non-linear interactions between size, quality, and location without overfitting.

## 4. Top 3 Predictive Features & Real Estate Insights
1. **`OverallQual`** (`0.1636` importance): Material and finish quality is the single strongest price driver; renovations that upgrade finish grade yield outsized returns.
2. **`TotalSF`** (`0.1211`): Total usable area across basement and upper floors scales property value more reliably than above-grade area alone.
3. **`GarageCars`** (`0.0784`) & **`Neighborhood`** (`0.0777`): Multi-car garage capacity and neighbourhood prestige (e.g., `NridgHt`, `NoRidge`) create sharp valuation tiers that agents should benchmark locally.

## 5. Next Steps for Production
To improve accuracy further in production:
- **Stacking Ensemble:** Blend `Tuned XGBoost` with `Lasso`/`Ridge` predictions, as linear and tree-based models make complementary errors on luxury tails.
- **Bayesian Optimisation (Optuna):** Replace 20-iteration random search with Bayesian hyperparameter tuning over a richer search space.
- **Spatial & Market Features:** Incorporate external locality signals (school ratings, transit proximity, recent neighbourhood price-per-sq-ft trends) and periodic retraining pipelines.
