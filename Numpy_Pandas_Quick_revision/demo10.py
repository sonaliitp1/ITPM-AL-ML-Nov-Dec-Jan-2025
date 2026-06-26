import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("loan_data2.csv")

# ==========================
# 1. Basic Info
# ==========================
print(df.head())
print(df.info())
print(df.describe())

# ==========================
# 2. Data Cleaning
# ==========================
# Fill missing values (if any)
df.fillna(df.mean(numeric_only=True), inplace=True)

# ==========================
# 3. Statistical Measures
# ==========================
print("\nMean:\n", df.mean(numeric_only=True))
print("\nMedian:\n", df.median(numeric_only=True))
print("\nVariance:\n", df.var(numeric_only=True))
print("\nStandard Deviation:\n", df.std(numeric_only=True))
print("\nSkewness:\n", df.skew(numeric_only=True))
print("\nKurtosis:\n", df.kurt(numeric_only=True))

# ==========================
# 4. Correlation Heatmap
# ==========================
plt.figure()
sns.heatmap(df.corr(numeric_only=True),cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

'''
coolwarm" is a diverging colormap, which means:
Cool colors (blue) → represent low values
Warm colors (red) → represent high values
White/light color → represents middle/neutral values (like 0 in correlation)

Dark Blue = Strong negative correlation (-1)
White = No correlation (0)
Dark Red = Strong positive correlation (+1)
'''


# ==========================
# 5. Scatter Plot
# ==========================
plt.figure()
plt.scatter(df["ApplicantIncome"], df["LoanAmount"])
plt.xlabel("Applicant Income")
plt.ylabel("Loan Amount")
plt.title("Income vs Loan Amount")
plt.show()

# ==========================
# 6. Outlier Detection (IQR)
# ==========================
Q1 = df["LoanAmount"].quantile(0.25)
Q3 = df["LoanAmount"].quantile(0.75)
IQR = Q3 - Q1

outliers = df[(df["LoanAmount"] < (Q1 - 1.5 * IQR)) | 
              (df["LoanAmount"] > (Q3 + 1.5 * IQR))]

print("\nOutliers:\n", outliers)


'''
0.99 ≈ Very strong positive correlation

This means:

When ApplicantIncome increases
LoanAmount also increases

When ApplicantIncome decreases
LoanAmount also decreases

Correlation	Meaning
0	    No relation
0.5 	Moderate
0.7+	Strong
0.9+	Very strong

Strong Positive Linear Relationship -- scatter graph
'''