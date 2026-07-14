# Predict marks based on study hours --- single linear regression 
# import libraries and modules
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd

# create data 

data={
    'Hours_study':[2,3,4,5,6,7,8,9,10],
    'Exam_score':[50,60,70,75,80,85,90,92,95]
    }

# convert data into dataframe 

df = pd.DataFrame(data)

print(df)

# separate depdendant and indepenadant variables from dataframe
X = df[["Hours_study"]]
Y = df["Exam_score"]
print(X)
print(Y)

# splitting data into training and testing 

X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

# create Linear Regression model

model = LinearRegression()

# Train the model 

model.fit(X_train,Y_train)

# model prediction

y_train_pred = model.predict(X_train)

# Comparision between actual training prediction and model training prdiction 

print("Actual Training Output(Y_train)",Y_train.values)

print("Model Predicted Training Output(y_train_pred)", y_train_pred.round(1))

# Test the model on testing data 

y_test_pred = model.predict(X_test)

# Comparision between actual testing prediction and model testing prdiction 

print("Actual Testing Output(Y_test)",Y_test.values)

print("Model Predicted Testing Output(y_test_pred)", y_test_pred.round(1))

#  Test the model on user input 

study_hrs = float(input("Enter Studyhrs which u want to predict the marks..."))

y_test_pred1 = model.predict([[study_hrs]])

print("Exam Score Predicted by Model :-",y_test_pred1.round(1))









