from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

iris = load_iris()

X = iris.data
y = iris.target

'''
le = LabelEncoder()

df["species"] = le.fit_transform(df["species"])

print(df.head())
'''

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = DecisionTreeClassifier(random_state=42)

params = {
    "criterion":["gini","entropy"],
    "max_depth":[2,3,4,5,6,7,8,9,10],
    "min_samples_split":[2,4,6,8,10]
}

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=params,
    n_iter=10,
    cv=5,
    scoring="accuracy",
  
)

random_search.fit(X_train,y_train)

print("Best Parameters")
print(random_search.best_params_)

print()

print("Best Cross Validation Accuracy")
print(random_search.best_score_)

prediction = random_search.predict(X_test)

print()

print("Testing Accuracy")
print(accuracy_score(y_test,prediction))


