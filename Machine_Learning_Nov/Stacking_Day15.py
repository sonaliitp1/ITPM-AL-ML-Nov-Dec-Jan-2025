from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# X = np.array([[2, 40],
#               [3, 45],
#               [8, 85],
#               [9, 90]])


data = pd.DataFrame({
    "hours":[2,3,8,9,10,11,12],
    "marks":[78,67,89,90,100,110,120]

})

X = data[["hours"]]
Y = data[["marks"]]
print(X)
print(Y)


X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2)

estimators = [
    ('dt', DecisionTreeClassifier()),
    ('knn', KNeighborsClassifier())
]

model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression()
)
model.fit(X_train,Y_train)
print("Accuracy:", model.score(X_test, Y_test))

'''
estimators
List of base models (Decision Tree + KNN)
final_estimator=LogisticRegression()
This is the meta model (level-1 model)
It learns how to combine predictions of base models
model.fit(X_train, y_train)

'''

