from sklearn.linear_model import LogisticRegression 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score 
import pandas as pd  

data = pd.read_csv("sales_data.csv")

print(data) 

X = data[["Age","Salary"]]

Y = data["Purchased"]

# print(X)

# print(Y)

# split data into training and testing 

X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

# Create LogisticRegression Model 

model = LogisticRegression()

# Train the model 

model.fit(X_train,Y_train)

# model prediction 

y_pred = model.predict(X_test)

print("Model Prediction:-",y_pred)

# Model Evaluation using accuracy_score 

accuracy = accuracy_score(Y_test,y_pred)

print("Accuracy :-",accuracy)


age = int(input("Enter Age"))
salary = int(input("Enter Salary"))

# predict on user defined data

prediction = model.predict([[age,salary]])

if prediction[0]==0:
    print("Customer will  not purchase the product")
else:
    print("Customer will purchase the product")












