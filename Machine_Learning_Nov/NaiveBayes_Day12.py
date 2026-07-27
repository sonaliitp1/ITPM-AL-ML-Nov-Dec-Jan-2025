import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load Dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = GaussianNB()
# Train Model
model.fit(X_train, y_train)
# Prediction
y_pred = model.predict(X_test)
print("Actual Output :-",y_test)
print("Predicted Output :-",y_pred)
# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))



'''
The Iris dataset has 3 classes:

Target Value	Flower Name
0	            Iris Setosa
1	            Iris Versicolor
2	            Iris Virginica

Rows = Actual Class
Columns = Predicted Class

Your matrix:

[[10  0  0]
 [ 0  9  0]
 [ 0  0 11]]

 can be represented as:

Actual \ Predicted	        Setosa (0)	        Versicolor (1)      	Virginica (2)
Setosa (0)	                    10	                0	                    0
Versicolor (1)	                0	                9	                    0
Virginica (2)	                0	                0	                    11

setsoa --  Tp -10 Fn - 0 Fp -0 Tn = 11+9 = 20
versicolor -- Tp 9 fn -0 fp-0 Tn - 10+11 =21

How to Read It?

First Row
[10 0 0]

Actual class = Setosa

10 Setosa predicted as Setosa 
0 Setosa predicted as Versicolor
0 Setosa predicted as Virginica


Second Row
[0 9 0]

Actual class = Versicolor

9 Versicolor predicted as Versicolor 
No mistakes

Third Row
[0 0 11]

Actual class = Virginica

11 Virginica predicted as Virginica 
No mistakes


Step 3: Total Test Samples

Add all values:

10+9+11=30

There were 30 test records.


Step 4: Correct Predictions

The diagonal elements are correct predictions:

10 + 9 + 11 = 30

Correct predictions = 30


Step 5: Incorrect Predictions

All off-diagonal elements are errors:

0+0+0+0+0+0 = 0

Wrong predictions = 0

Step 6: Accuracy Formula

Accuracy=
Correct Predictions/Total Predictions

Substituting values:

Accuracy= 30/30  = 100%

Tp - 11 FN - 0 FP - 0 TN -10 +0+0+9=19​
Accuracy=1.0
'''

'''
Simple Rule for Confusion Matrix

For N classes, confusion matrix size will be:

N×N

Binary Classification (Yes/No) → 2×2 matrix
Iris Dataset (3 flowers) → 3×3 matrix
Digit Recognition (0–9) → 10×10 matrix


'''