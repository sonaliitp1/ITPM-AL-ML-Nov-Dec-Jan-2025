from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report,precision_score,recall_score,f1_score

# Load Dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create Model
rf = RandomForestClassifier(
    n_estimators=100,    # number of decision trees
    criterion="entropy" # citerion literals =["gini","entropy","log_loss"]
    
)

# Train Model
rf.fit(X_train, y_train)

# Prediction
y_pred = rf.predict(X_test)

# Metrix Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

# print("\nPrecision:")
# print(precision_score(y_test, y_pred))

# print("\nRecall:")
# print(recall_score(y_test, y_pred))

# print("\nF1 Score:")
# print(f1_score(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

''''
The Confusion Matrix is one of the most important evaluation metrics in Machine Learning. It shows how many predictions are correct and how many are incorrect.


Rows = Actual values
Columns = Predicted values


Macro average calculates the metric for each class separately and then takes the simple average.

For Precision:

1.00+1.00+1.00/3 =1.00


Weighted average also computes the metric for each class, but weights each class according to its support.

Formula for Precision:


(1.00×10)+(1.00×9)+(1.00×11)/30= 1.00
'''