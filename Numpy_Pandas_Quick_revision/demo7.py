import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("loan_data.csv")

# Convert Loan_Status to numeric
df["Loan_Status"] = df["Loan_Status"].map({"Approved": 1, "Rejected": 0})

# Correlation matrix
corr = df.corr()

print(corr)

# Heatmap
plt.figure(figsize=(8,5))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Loan Data Correlation Heatmap with Loan Status")
plt.show()


'''
What You Will Observe

Credit_History vs Loan_Status → Strong Positive

 If credit history = 1 → loan likely approved

ApplicantIncome vs Loan_Status → Moderate Positive

Higher income → better chances

LoanAmount vs Loan_Status → Slight relation

 Very high loans may sometimes be risky
'''