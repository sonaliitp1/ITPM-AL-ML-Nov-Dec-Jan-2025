import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================================
# Load Dataset
# ==========================================================

url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
data = pd.read_csv(url)

# Features and Target
X = data.drop("medv", axis=1)
y = data["medv"]

# ==========================================================
# Split Data
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================================
# Ridge Regression
# ==========================================================

ridge = Ridge(alpha=1.0)

ridge.fit(X_train, y_train)

ridge_pred = ridge.predict(X_test)

ridge_mse = mean_squared_error(y_test, ridge_pred)
ridge_rmse = np.sqrt(ridge_mse)
ridge_r2 = r2_score(y_test, ridge_pred)

print("========== Ridge Regression ==========")
print("Mean Squared Error :", ridge_mse)
print("Root Mean Squared Error :", ridge_rmse)
print("R2 Score :", ridge_r2)

# ==========================================================
# Lasso Regression
# ==========================================================

lasso = Lasso(alpha=0.1)

lasso.fit(X_train, y_train)

lasso_pred = lasso.predict(X_test)

lasso_mse = mean_squared_error(y_test, lasso_pred)
lasso_rmse = np.sqrt(lasso_mse)
lasso_r2 = r2_score(y_test, lasso_pred)

print("\n========== Lasso Regression ==========")
print("Mean Squared Error :", lasso_mse)
print("Root Mean Squared Error :", lasso_rmse)
print("R2 Score :", lasso_r2)

# ==========================================================
# Comparison Table
# ==========================================================

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Ridge Prediction": ridge_pred,
    "Lasso Prediction": lasso_pred
})

print("\nActual vs Predicted\n")
print(comparison.head(10))

# ==========================================================
# Performance Comparison
# ==========================================================

performance = pd.DataFrame({
    "Model": ["Ridge Regression", "Lasso Regression"],
    "MSE": [ridge_mse, lasso_mse],
    "RMSE": [ridge_rmse, lasso_rmse],
    "R2 Score": [ridge_r2, lasso_r2]
})

print("\nModel Performance\n")
print(performance)


