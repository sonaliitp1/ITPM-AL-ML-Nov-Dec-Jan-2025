from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score


# Step 2 Load Dataset
iris = load_iris()

X = iris.data
y = iris.target


# Step 3 Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Step 4 Model
model = DecisionTreeClassifier()

# Step 5 Parameter Grid
params = {
    "criterion":["gini","entropy"],
    "max_depth":[2,3,4,5,6],
    "min_samples_split":[2,4,6]
}

# Total combinations
# 2 × 5 × 3

# =30 combinations

# Step 6 Grid Search
grid = GridSearchCV(
    estimator=model,
    param_grid=params,
    cv=5,
    
)

grid.fit(X_train,y_train)

# Step 7 Best Parameters
print("Best Parameters")
print(grid.best_params_)

print()

print("Best Accuracy")
print(grid.best_score_)


# Step 8 Predict

prediction = grid.predict(X_test)

print("Testing Accuracy")

print(accuracy_score(y_test,prediction))
