import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error


# =====================================================
# 1. Create a simple customer dataset
# =====================================================

data = {
    "Age": [18, 20, 22, 24, 26, 28, 30, 32, 34, 36,
            38, 40, 42, 44, 46, 48, 50, 52, 54, 56,
            58, 60],

    "Spending_Score": [20, 25, 32, 40, 48, 55, 65, 72,
                       78, 82, 85, 88, 85, 82, 75, 68,
                       60, 52, 43, 35, 28, 20]
}

df = pd.DataFrame(data)

print("Customer Dataset:")
print(df)


# =====================================================
# 2. Separate X and y
# =====================================================

X = df[["Age"]]
y = df["Spending_Score"]


# =====================================================
# 3. Split data into training and testing
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =====================================================
# 4. UNDERFITTING MODEL
# =====================================================
# Degree 1 = Linear Regression
# It can only learn a straight line.

underfit_model = make_pipeline(
    PolynomialFeatures(degree=1),
    LinearRegression()
)

underfit_model.fit(X_train, y_train)


# Predictions
underfit_train_prediction = underfit_model.predict(X_train)
underfit_test_prediction = underfit_model.predict(X_test)


# Calculate errors
underfit_train_error = mean_squared_error(
    y_train,
    underfit_train_prediction
)

underfit_test_error = mean_squared_error(
    y_test,
    underfit_test_prediction
)


print("\n==============================")
print("UNDERFITTING MODEL")
print("==============================")

print("Training Error:",
      underfit_train_error)

print("Testing Error:",
      underfit_test_error)


# =====================================================
# 5. OVERFITTING MODEL
# =====================================================
# Degree 10 = Very complex polynomial
# It can learn the training data too closely.

overfit_model = make_pipeline(
    PolynomialFeatures(degree=10),
    LinearRegression()
)

overfit_model.fit(X_train, y_train)


# Predictions
overfit_train_prediction = overfit_model.predict(X_train)
overfit_test_prediction = overfit_model.predict(X_test)


# Calculate errors
overfit_train_error = mean_squared_error(
    y_train,
    overfit_train_prediction
)

overfit_test_error = mean_squared_error(
    y_test,
    overfit_test_prediction
)


print("\n==============================")
print("OVERFITTING MODEL")
print("==============================")

print("Training Error:",
      overfit_train_error)

print("Testing Error:",
      overfit_test_error)


# =====================================================
# 6. Visualize both models
# =====================================================

X_plot = np.linspace(
    X.min(),
    X.max(),
    200
).reshape(-1, 1)


plt.figure(figsize=(10, 6))


# Actual customer data
plt.scatter(
    X,
    y,
    label="Customer Data"
)


# Underfitting line
plt.plot(
    X_plot,
    underfit_model.predict(X_plot),
    label="Underfitting (Degree 1)",
    linewidth=3
)


# Overfitting curve
plt.plot(
    X_plot,
    overfit_model.predict(X_plot),
    label="Overfitting (Degree 10)",
    linewidth=3
)


plt.xlabel("Customer Age")
plt.ylabel("Spending Score")

plt.title(
    "Customer Spending: Underfitting vs Overfitting"
)

plt.legend()
plt.grid(True)

plt.show()

'''
Age → input
Spending Score → output
Degree 1 → underfitting
Degree 10 → overfitting


poly = PolynomialFeatures(degree=10)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

model = LinearRegression()

model.fit(X_train_poly, y_train)

prediction = model.predict(X_test_poly)

There are several steps to manage.

With make_pipeline()

You can combine everything:

model = make_pipeline(
    PolynomialFeatures(degree=10),
    LinearRegression()
)

Then simply:

model.fit(X_train, y_train)

prediction = model.predict(X_test)

Scikit-learn automatically does:

X_train
   ↓
PolynomialFeatures
   ↓
LinearRegression.fit()

And during prediction:

X_test
   ↓
PolynomialFeatures
   ↓
LinearRegression.predict()


Why is it useful?

Suppose later you have three steps:

model = make_pipeline(
    StandardScaler(),
    PolynomialFeatures(degree=5),
    LinearRegression()
)

The pipeline becomes:

Original Data
     ↓
StandardScaler
     ↓
PolynomialFeatures
     ↓
LinearRegression
     ↓
Prediction
'''