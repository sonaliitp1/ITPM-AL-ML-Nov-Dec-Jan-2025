# Employee Salary Analysis

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Dataset
data = {
    "Employee": ["A", "B", "C", "D", "E", "F", "G"],
    "Salary": [25000, 50000, 30000, 120000, 28000, 70000, 45000],
    "Department": ["IT", "HR", "IT", "Management", "HR", "IT", "Finance"],
    "Experience": [1, 5, 2, 10, 3, 6, 4]
}

df = pd.DataFrame(data)
print(df)
# 1. Basic Statistics
print("Mean Salary:", np.mean(df["Salary"]))
print("Median Salary:", np.median(df["Salary"]))
print("Std Dev:", np.std(df["Salary"]))

# 2. Department-wise Analysis
dept_avg = df.groupby("Department")["Salary"].mean()
dept_max = df.groupby("Department")["Salary"].max()
dept_count = df["Department"].value_counts()

print("\nDept Avg:\n", dept_avg)
print("\nDept Max:\n", dept_max)
print("\nEmployee Count:\n", dept_count)

# 3. Salary Categories (Banding)
def salary_band(s):
    if s > 80000:
        return "High"
    elif s >= 40000:
        return "Medium"
    else:
        return "Low"

df["Salary_Band"] = df["Salary"].apply(salary_band)

# 4. Experience vs Salary (Correlation)
correlation = df["Experience"].corr(df["Salary"])

print("\nCorrelation (Exp vs Salary):", correlation)

# 5. Top & Bottom Performers
top_earners = df.nlargest(3, "Salary")
low_earners = df.nsmallest(3, "Salary")

# 6. Salary Increment Simulation (10%)

df["Incremented_Salary"] = df["Salary"] * 1.10

# 7. Outlier Detection (IQR Method Interquartile Range)

Q1 = df["Salary"].quantile(0.25)
Q3 = df["Salary"].quantile(0.75)
print("Quntitle:-",Q1)
print(Q3)
IQR = Q3 - Q1

outliers = df[(df["Salary"] < (Q1 - 1.5 * IQR)) |  
              (df["Salary"] > (Q3 + 1.5 * IQR))]

# 8. Sorting
sorted_df = df.sort_values(by="Salary", ascending=False)

print("\nTop Earners:\n", top_earners)
print("\nLow Earners:\n", low_earners)
print("\nOutliers:\n", outliers)

# 9. Visualization

# Department-wise average salary
dept_avg.plot(kind='bar', title="Avg Salary by Department")
plt.ylabel("Salary")
plt.show()

# Salary distribution
plt.hist(df["Salary"], bins=5)
plt.title("Salary Distribution")
plt.show()

# Experience vs Salary
plt.scatter(df["Experience"], df["Salary"])
plt.title("Experience vs Salary")
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.show()