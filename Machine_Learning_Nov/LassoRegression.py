import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, r2_score

# Load Dataset
url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
data = pd.read_csv(url)

# Features and Target
X = data.drop("medv", axis=1)
y = data["medv"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = Lasso(alpha=0.1)

# Train
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MSE :", mse)
print("RMSE :", rmse)
print("R2 Score :", r2)

# Coefficients
coef = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("\nFeature Coefficients")
print(coef)

'''
Lasso vs Ridge Regression
Feature         	Ridge Regression	            Lasso Regression
Penalty         	L2	                                L1
Formula	            α∑w²	                            α∑|w|
Removes Features	No	                                Yes
Coefficients	    Become small	                    Can become exactly 0
Feature Selection	No	                                Yes
Best Use	        When all features are useful	    When many features are irrelevant

What is Alpha?
Alpha controls the strength of regularization.

Small alpha → Less regularization → Model is closer to Linear Regression.
Large alpha → More regularization → Simpler model, but it may underfit.


Which Alpha Should You Try?

A common set of values is:

alphas = [0.001, 0.01, 0.1, 1, 10, 100]



Effect of Different Alpha Values
Alpha	            Effect
0	                Same as Linear Regression
0.01	            Very little regularization
0.1	                Moderate regularization
1	                Strong regularization
10	                Most coefficients become 0 (underfitting)

'''