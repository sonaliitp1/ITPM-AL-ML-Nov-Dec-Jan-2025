# Import libraries
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

# Example: Iris dataset
from sklearn.datasets import load_iris

iris = load_iris()

X = iris.data
y = iris.target

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# --------------------------------------------------
# 2. Split Dataset
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# 3. Feature Scaling
# --------------------------------------------------

# KNN is distance-based, so scaling is important
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --------------------------------------------------
# 4. Create KNN Model
# --------------------------------------------------

knn = KNeighborsClassifier(
    n_neighbors=5
)

# --------------------------------------------------
# 5. Train Model
# --------------------------------------------------

knn.fit(X_train, y_train)

# --------------------------------------------------
# 6. Make Predictions
# --------------------------------------------------

# Training prediction
y_train_pred = knn.predict(X_train)

# Testing prediction
y_pred = knn.predict(X_test)

# Training accuracy
train_accuracy = accuracy_score(y_train, y_train_pred)

# Testing accuracy
test_accuracy = accuracy_score(y_test, y_pred)

print("\n--- Training and Testing Accuracy ---")
print("Training Accuracy:", train_accuracy)
print("Testing Accuracy :", test_accuracy)
# --------------------------------------------------
# 7. Classification Evaluation Metrics
# --------------------------------------------------

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

# Precision
precision = precision_score(
    y_test,
    y_pred,
    average="weighted"
)

# Recall
recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)

# F1 Score
f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

print("\n--- Evaluation Metrics ---")

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)

# --------------------------------------------------
# 8. Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# --------------------------------------------------
# 9. Classification Report
# --------------------------------------------------

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))

''''
Accuracy means:

Out of all predictions, how many were correct?

Formula:

Accuracy = Correct Predictions / Total Predictions

Accuracy = 28 / 30
         = 0.9333
'''