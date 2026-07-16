import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

# Load Dataset
url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
data = pd.read_csv(url)

print(data)

#Features and Target
X = data.drop("medv", axis=1)
y = data["medv"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Ridge Regression Model
model = Ridge(alpha=1.0) # hyperparameter tuning

# Train
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)

comparison = pd.DataFrame({
    "Actual Price": y_train.values,
    "Predicted Price": y_train_pred
})

print(comparison.head(10))

# Prediction
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error :", mse)
print("Root Mean Squared Error :", rmse)
print("R2 Score :", r2)

# Comparison
comparison1 = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nActual vs Predicted\n")
print(comparison1.head(10))

# Plot
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.show()




'''

Explanation of alpha in Ridge Regression
Alpha Value	        Effect	                        Model Behavior
0	                No regularization	            Same as Linear Regression
0.1	                Very small penalty	            Coefficients change slightly
1.0	                Default penalty	                Good balance in many cases
10	                Strong penalty	                Coefficients shrink more
100	                Very strong penalty	            Risk of underfitting

from sklearn.linear_model import RidgeCV

# Candidate alpha values
alphas = [0.001, 0.01, 0.1, 1, 10, 100, 1000]

# Automatically select the best alpha
ridge_cv = RidgeCV(alphas=alphas, cv=5)
ridge_cv.fit(X_train, y_train)

print("Best Alpha:", ridge_cv.alpha_)

# Prediction
y_pred = ridge_cv.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred))
'''