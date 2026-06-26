import pandas as pd

data = {
    "ApplicantIncome": [5000, 6000, 2500, 7000, 4000],
    "LoanAmount": [200, 250, 120, 300, 180] 
}

df = pd.DataFrame(data)

# Save CSV
df.to_csv("loan_data.csv", index=False)

# Read CSV
df = pd.read_csv("loan_data.csv")

print(df)

# Variance & Std Dev
print("Mean:-",df["LoanAmount"].mean())
print("\nLoanAmount Variance:", df["LoanAmount"].var())
print("LoanAmount Std Dev:", df["LoanAmount"].std())

import matplotlib.pyplot as plt

# Histogram
df["LoanAmount"].plot(kind="hist", title="Loan Amount Distribution")
plt.show()

# Boxplot (to see spread + outliers)
df["LoanAmount"].plot(kind="box", title="Loan Amount Boxplot")
plt.show()

'''
Lower whisker ≈ 120
Q1 ≈ 180   == n+1/4  
Median ≈ 200
Q3 ≈ 250
Upper whisker ≈ 300

 There are NO outliers in your data
 Outliers are calculated using IQR:

 IQR = 250 - 180 = 70

  Lower Limit = Q1 -1.5 * IQR   
  Upper Limit = Q3 +1.5 * IQR     


Lower limit = 180 - (1.5 × 70) = 75
Upper limit = 250 + (1.5 × 70) = 355

Your data range:
Min = 120
Max = 300

All values lie between 75 and 355
'''