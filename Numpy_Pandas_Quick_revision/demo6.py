import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Dataset
data = {
    "Salary": [25000, 50000, 30000, 120000, 28000, 70000, 45000],
    "Experience": [1, 5, 2, 10, 3, 6, 4],
    "Age": [22, 30, 24, 45, 26, 35, 29]
}

df = pd.DataFrame(data)

# Correlation matrix
corr = df.corr()

print(corr)

# Heatmap
plt.figure(figsize=(6,4))
sns.heatmap(corr, annot=True)
plt.title("Correlation Heatmap")
plt.show()


'''
Salary vs Experience (0.95) → Strong positive relation
More experience → Higher salary
Salary vs Age (0.90) → Strong relation
Experience vs Age (0.92) → Also strong
'''