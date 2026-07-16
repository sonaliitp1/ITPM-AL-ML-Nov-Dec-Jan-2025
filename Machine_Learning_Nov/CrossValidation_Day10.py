from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

iris = load_iris()
X = iris.data
y = iris.target
model = LogisticRegression(max_iter=200)
scores = cross_val_score(model, X, y, cv=3)
print("Accuracy of each fold")
print(scores)
print()
print("Average Accuracy")
print(scores.mean())
