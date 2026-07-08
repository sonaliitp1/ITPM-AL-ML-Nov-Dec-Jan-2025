from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
import numpy as np

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Create model
model = LogisticRegression(max_iter=500)

# Sequential Feature Selection
selector = SequentialFeatureSelector(
    model,
    n_features_to_select=2,
    direction='forward'
)

selector.fit(X, y)

# Boolean mask
print("Support:", selector.get_support())

# Convert feature names to NumPy array
feature_names = np.array(iris.feature_names)

# Selected feature names
selected_features = feature_names[selector.get_support()]

print("\nSelected Features:")
print(selected_features)