# ==============================
# 1. Import Libraries
# ==============================
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


df = pd.read_csv("loan_data1.csv")
print(df.head())

print("Original Data:\n", df)

# ==============================
# 4. Data Cleaning
# ==============================

# Fill missing values
df["Income"] = df["Income"].fillna(df["Income"].mean())
df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())

# Convert categorical to numeric

df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
df["Loan_Status"] = df["Loan_Status"].map({"Approved": 1, "Rejected": 0})

print("\nCleaned Data:\n", df)

# ==============================
# 5. Data Processing & Manipulation
# ==============================

# Create new feature
df["Loan_Income_Ratio"] = df["LoanAmount"] / df["Income"]

# Filtering approved loans
approved_loans = df[df["Loan_Status"] == 1]

# Group by Gender
group_data = df.groupby("Gender")["Income"].mean()

print("\nApproved Loans:\n", approved_loans)
print("\nAverage Income by Gender:\n", group_data)

# ==============================
# 6. NumPy Operations
# ==============================

income_array = np.array(df["Income"])

print("\nNumPy Calculations:")
print("Mean Income:", np.mean(income_array))
print("Standard Deviation:", np.std(income_array))

# ==============================
# 7. Correlation Heatmap
# ==============================

plt.figure(figsize=(8,5))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")

'''
coolwarm" is a diverging colormap, which means:

Cool colors (blue) → represent low values
Warm colors (red) → represent high values
White/light color → represents middle/neutral values (like 0 in correlation)

Dark Blue = Strong negative correlation (-1)
White = No correlation (0)
Dark Red = Strong positive correlation (+1)
'''

plt.title("Correlation Heatmap")
plt.show()

# ==============================
# 8. Scatter Plot
# ==============================

sns.scatterplot(x="Income", y="LoanAmount", hue="Loan_Status", data=df)
plt.title("Income vs Loan Amount")
plt.show()

# ==============================
# 9. Summary Statistics
# ==============================

print("\nSummary Statistics:\n", df.describe())
print("\nCorrelation Matrix:\n", df.corr())