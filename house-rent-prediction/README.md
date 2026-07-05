# House Rent Prediction

Predicts monthly house rent from property features (city, size, BHK, furnishing status,
floor, building age, etc.) by training and comparing a **Linear Regression** model against
a **Random Forest Regressor**.

## Results

| Model              | R² Score | MAE (₹)  | RMSE (₹) |
|--------------------|----------|----------|----------|
| Linear Regression  | 0.54     | 21,398   | 25,729   |
| Random Forest      | **0.95** | 6,135    | 8,798    |

Random Forest substantially outperforms Linear Regression here, which makes sense — rent
is driven by non-linear interactions (e.g. the value of an extra bedroom differs a lot
between Mumbai and Dehradun), which tree-based models capture naturally and a linear
model cannot.

## Project structure

```
house-rent-prediction/
├── data/
│   └── house_rent_data.csv       # dataset (2000 rows, 11 features)
├── src/
│   ├── generate_data.py          # builds the dataset
│   └── train_model.py            # preprocessing, training, evaluation, plots
├── plots/
│   ├── correlation_heatmap.png
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   └── rent_by_city.png
├── results.csv
└── README.md
```

## How it works

1. **Data**: Property records with `City`, `Size_sqft`, `BHK`, `Bathroom`, `Floor`,
   `Total_Floors`, `Building_Age`, `Furnishing_Status`, `Area_Type`, `Tenant_Preferred`,
   and target `Rent`.
2. **Preprocessing**: Categorical columns are label-encoded. Features are standardized
   for the linear model (tree-based models don't need scaling, but it's applied
   consistently for a single preprocessing path).
3. **Models**: `LinearRegression` and `RandomForestRegressor` (200 trees, max depth 12),
   both from scikit-learn.
4. **Evaluation**: R², MAE, and RMSE on an 80/20 train-test split.
5. **Visualization**: correlation heatmap, actual-vs-predicted scatter plots for both
   models, Random Forest feature importances, and rent distribution by city (Matplotlib +
   Seaborn).

## Run it yourself

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python3 src/generate_data.py   # builds data/house_rent_data.csv
python3 src/train_model.py     # trains models, prints metrics, saves plots/
```

## Key insight

City and property size dominate rent, as shown in `plots/feature_importance.png` — this
matches real-world rental market behavior, where location and square footage are by far
the strongest price signals.

## Notes on the dataset

The dataset used here is synthetically generated (`src/generate_data.py`) using a rent
formula based on city cost-of-living tiers, size, BHK, furnishing premium, building age,
and floor, with added noise — built to mirror the structure of real listing data
(e.g. Indian rental listing datasets) so the modeling pipeline and results generalize to
real data with the same features.
