import pandas as pd

data = [120, 150, 180, 200, 210, 220, 250, 300, 400]

df = pd.DataFrame({"LoanAmount": data})

print("Mean:", df["LoanAmount"].mean())
print("Std Dev:", df["LoanAmount"].std())
print("Skewness:", df["LoanAmount"].skew())