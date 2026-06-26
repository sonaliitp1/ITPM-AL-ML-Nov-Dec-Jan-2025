from sklearn.preprocessing import StandardScaler, MinMaxScaler
import pandas as pd

data = pd.DataFrame({
    "Salary": [20000, 50000, 80000,40000,70000],
    "Experience": [1, 3, 5,7,8]
})

# Standardization
scaler = StandardScaler()
std_scaled = scaler.fit_transform(data)

# Normalization
minmax = MinMaxScaler()
minmax_scaled = minmax.fit_transform(data)

print(std_scaled)
print(minmax_scaled)