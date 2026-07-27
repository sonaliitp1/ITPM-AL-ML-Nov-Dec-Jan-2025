import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
# Load Iris Dataset

iris = load_iris()
# Features
X = iris.data
# Target
y = iris.target
# Display dataset information

print("Feature Names:")
print(iris.feature_names)

print("\nTarget Names:")
print(iris.target_names)


# Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# Create SVM Model

model = SVC(
    kernel='linear',   # Linear SVM
    C=1.0   #C controls the penalty for misclassification.
)
#Higher C → tries to classify every training point correctly (less tolerance for errors)
#Lower C → allows some mistakes but creates a wider margin

# Train the model

model.fit(X_train, y_train)


# Prediction

y_pred = model.predict(X_test)


# Model Evaluation

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)


print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))


# Predict new flower

new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

print("\nPredicted Class:")
print(iris.target_names[prediction][0])