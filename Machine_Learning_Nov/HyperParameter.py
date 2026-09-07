import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score


# 1. Load dataset
df = pd.read_csv("heart.csv")

# 2. Separate X and y
X = df.drop("target", axis=1)
y = df["target"]


# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# ==================================================
# 4. Normal Random Forest
# ==================================================

model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("Normal Random Forest Accuracy:",
      accuracy_score(y_test, prediction))


# ==================================================
# 5. GridSearchCV
# ==================================================

parameters = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10],
    "min_samples_split": [2, 5]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    parameters,
    cv=5,
    scoring="accuracy"
)

grid.fit(X_train, y_train)

print("\nGridSearchCV")
print("Best Parameters:", grid.best_params_)
print("Best CV Score:", grid.best_score_)

best_grid_model = grid.best_estimator_

prediction = best_grid_model.predict(X_test)

print("Test Accuracy:",
      accuracy_score(y_test, prediction))


# ==================================================
# 6. RandomizedSearchCV
# ==================================================

parameters = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [5, 10, 15, 20],
    "min_samples_split": [2, 5, 10]
}

random_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    parameters,
    n_iter=5,
    cv=5,
    scoring="accuracy",
    random_state=42
)

random_search.fit(X_train, y_train)

print("\nRandomizedSearchCV")
print("Best Parameters:",
      random_search.best_params_)

print("Best CV Score:",
      random_search.best_score_)

best_random_model = random_search.best_estimator_

prediction = best_random_model.predict(X_test)

print("Test Accuracy:",
      accuracy_score(y_test, prediction))