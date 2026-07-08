import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2

# Dataset
df = pd.DataFrame({
    'Gender':[1,1,1,0,0,0,1,0,1,0],
    'Married':[1,0,1,1,0,0,1,0,1,1],
    'Education':[1,2,3,2,1,2,3,1,2,3],
    'Purchased':[1,1,0,1,0,0,1,0,1,0]
})

# Features and Target
X = df.drop('Purchased', axis=1)
y = df['Purchased']

# Apply Chi-Square Test
selector = SelectKBest(score_func=chi2, k=2)
X_new = selector.fit_transform(X, y)

# Create DataFrame of scores
scores = pd.DataFrame({
    "Feature": X.columns,
    "Chi-Square Score": selector.scores_,
    "P-value": selector.pvalues_
})

print("Chi-Square Scores")
print(scores)

print("Selected Features:")
print(X.columns[selector.get_support()])


