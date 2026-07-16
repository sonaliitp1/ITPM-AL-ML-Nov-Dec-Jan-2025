import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import Lasso

# Load Dataset
url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
data = pd.read_csv(url)

X = data.drop("medv", axis=1)
y = data["medv"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Candidate alpha values
parameters = {
    "alpha": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]
}

lasso = Lasso(max_iter=10000)

grid = GridSearchCV(
    estimator=lasso,
    param_grid=parameters,
    cv=5,
    scoring="r2"
)

grid.fit(X_train, y_train)

print("Best Alpha :", grid.best_params_)
print("Best R2 Score :", grid.best_score_)