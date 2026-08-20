import pandas as pd
from scipy.stats import chi2_contingency

# Observed data
data = pd.DataFrame(
    {
        "Purchased": [30, 10],
        "Not Purchased": [20, 40]
    },
    index=["Male", "Female"]
)

print(data)

# Chi-Square test
chi2_stat, p_value, df, expected = chi2_contingency(data)

print("Chi-Square:", chi2_stat)
print("P-value:", p_value)
print("Degrees of Freedom:", df)

print("Expected Frequencies:")
print(expected)

''''
Observed Data
      ↓
Expected Frequencies
      ↓
Chi-Square Statistic
      ↓
Degrees of Freedom
      ↓
P-value
      ↓
Compare p-value with 0.05
      ↓
Reject H₀ or Fail to Reject H₀
'''