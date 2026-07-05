"""
House Rent Prediction
----------------------
Trains and compares a Linear Regression and a Random Forest Regressor to predict
monthly house rent from property features (location, size, furnishing status, etc).

Run:
    python3 src/train_model.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

sns.set_style("whitegrid")

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
df = pd.read_csv("data/house_rent_data.csv")
print("Dataset loaded:", df.shape)
print(df.describe(include="all").T[["count", "mean", "std", "min", "max"]].head(5))

# ---------------------------------------------------------------------------
# 2. Preprocess
# ---------------------------------------------------------------------------
categorical_cols = ["City", "Furnishing_Status", "Area_Type", "Tenant_Preferred"]
encoders = {}
df_encoded = df.copy()
for col in categorical_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])
    encoders[col] = le

X = df_encoded.drop(columns=["Rent"])
y = df_encoded["Rent"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Linear Regression benefits from scaling; Random Forest doesn't need it,
# but scaling does no harm to RF and keeps one preprocessing path for both.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 3. Train models
# ---------------------------------------------------------------------------
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)

rf = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42)
rf.fit(X_train, y_train)  # RF trained on unscaled data (tree splits are scale-invariant)
rf_pred = rf.predict(X_test)

# ---------------------------------------------------------------------------
# 4. Evaluate
# ---------------------------------------------------------------------------
def evaluate(name, y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n{name}")
    print(f"  R^2 score : {r2:.4f}")
    print(f"  MAE       : {mae:,.0f}")
    print(f"  RMSE      : {rmse:,.0f}")
    return r2, mae, rmse

lr_r2, lr_mae, lr_rmse = evaluate("Linear Regression", y_test, lr_pred)
rf_r2, rf_mae, rf_rmse = evaluate("Random Forest", y_test, rf_pred)

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "R2": [lr_r2, rf_r2],
    "MAE": [lr_mae, rf_mae],
    "RMSE": [lr_rmse, rf_rmse],
})
results.to_csv("results.csv", index=False)
print("\nSaved results.csv")

# ---------------------------------------------------------------------------
# 5. Visualizations
# ---------------------------------------------------------------------------

# 5a. Correlation heatmap
plt.figure(figsize=(9, 7))
sns.heatmap(df_encoded.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("plots/correlation_heatmap.png", dpi=150)
plt.close()

# 5b. Actual vs predicted (both models side-by-side)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, (name, pred, r2) in zip(
    axes, [("Linear Regression", lr_pred, lr_r2), ("Random Forest", rf_pred, rf_r2)]
):
    ax.scatter(y_test, pred, alpha=0.4, s=18)
    lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5)
    ax.set_xlabel("Actual Rent")
    ax.set_ylabel("Predicted Rent")
    ax.set_title(f"{name} (R² = {r2:.3f})")
plt.tight_layout()
plt.savefig("plots/actual_vs_predicted.png", dpi=150)
plt.close()

# 5c. Random Forest feature importance
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(8, 6))
importances.plot(kind="barh", color="#3b6fa0")
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("plots/feature_importance.png", dpi=150)
plt.close()

# 5d. Rent distribution by city
plt.figure(figsize=(9, 5.5))
sns.boxplot(data=df, x="City", y="Rent")
plt.title("Rent Distribution by City")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("plots/rent_by_city.png", dpi=150)
plt.close()

print("\nSaved 4 plots to plots/")
print("\nDone.")
