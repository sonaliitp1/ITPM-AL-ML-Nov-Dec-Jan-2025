import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("salary_data.csv")

print("Dataset")
print(data)

# -----------------------------
# Input and Output
# -----------------------------
X = data[['Experience']]
Y = data['Salary']

# -----------------------------
# Split Dataset
# -----------------------------
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# ====================================================
# LINEAR REGRESSION
# ====================================================

print("\n==============================")
print("LINEAR REGRESSION")
print("==============================")

linear_model = LinearRegression()

linear_model.fit(X_train, Y_train)

linear_prediction = linear_model.predict(X_test)

print("Actual Salary")
print(Y_test.values)

print("\nPredicted Salary")
print(linear_prediction)

# Predict Salary using Linear Regression

experience = float(input("\nEnter Years of Experience : "))

linear_salary = linear_model.predict([[experience]])

print("\nPredicted Salary using Linear Regression = ",
      round(linear_salary[0],2))

# ====================================================
# POLYNOMIAL REGRESSION
# ====================================================

print("\n==============================")
print("POLYNOMIAL REGRESSION")
print("==============================")

poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train)

X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()

poly_model.fit(X_train_poly, Y_train)

poly_prediction = poly_model.predict(X_test_poly)

print("Actual Salary")
print(Y_test.values)

print("\nPredicted Salary")
print(poly_prediction)


# Predict Salary using Polynomial Regression

poly_salary = poly_model.predict(poly.transform([[experience]]))

print("\nPredicted Salary using Polynomial Regression = ",
      round(poly_salary[0],2))

# # ====================================================
# # COMPARISON
# # ====================================================

# print("\n==============================")
# print("COMPARISON")
# print("==============================")

# print("Experience :", experience)

# print("Linear Regression Salary     : ", round(linear_salary[0],2))

# print("Polynomial Regression Salary : ", round(poly_salary[0],2))


