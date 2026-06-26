import pandas as pd
import matplotlib.pyplot as plt

# Sample dataset
data = {
    "ApplicantIncome": [5000, 6000, 8000, 4000, 7500, 5200, 9000, 3000, 7000, 5800],
    "LoanAmount": [120, 150, 200, 100, 180, 130, 220, 90, 170, 140],
    "Credit_History": [1,1,1,0,1,1,1,0,1,1]
}

df = pd.DataFrame(data)

# Scatter Plot
plt.scatter(df["ApplicantIncome"], df["LoanAmount"], c=df["Credit_History"])
plt.title("Income vs Loan Amount (Colored by Credit History)")
plt.xlabel("Applicant Income")
plt.ylabel("Loan Amount")
plt.show()