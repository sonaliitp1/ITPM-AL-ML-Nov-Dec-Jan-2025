import pandas as pd

# data = [120, 150, 180, 200, 210, 220, 250, 300, 400]

data= [12, 150, 18, 200, 210, 220, 250, 290, 300]

df = pd.DataFrame({"LoanAmount": data})

print("Mean:", df["LoanAmount"].mean())
print("Std Dev:", df["LoanAmount"].std())
print("Skewness:", df["LoanAmount"].skew())
print("Kurtosis:", df["LoanAmount"].kurt())

'''High Std Dev (68.55) = wide spread
Positive Skewness = right tail
Positive Kurtosis = outliers present'''

'''
Mean will be around 183–185

Std Dev will be high

Data ranges from 12 - 300

Huge gap wide spread

Distribution is left-skewed

Extreme values: 12 and 18

Also high values: 290, 300

Outliers exist on both sides (especially lower side)

 
Std Dev
High = Data is widely spread

 Skewness
 Negative = Left tail (small values pulling data)

Kurtosis
Positive = Outliers present
'''