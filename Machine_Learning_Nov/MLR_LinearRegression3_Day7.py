from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd 
from sklearn.datasets import load_iris 

# load iris dataset 

iris = load_iris() 

df = pd.DataFrame(iris.data,columns=iris.feature_names)

print(df)

# split in X and Y 

# X = df.iloc[:,2:4]

X =df[["petal length (cm)","petal width (cm)"]]

# Y = df.iloc[:,0]

Y = df["sepal length (cm)"]

# split data into training and testing 

X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

# create model

model = LinearRegression() 

# Train the model 

model.fit(X_train,Y_train)

# model prediction 

y_pred = model.predict(X_test)

# Comparision Actual Testing and Model Testing 

print("Actual Testing Data:-",Y_test.values)

print("Predicted Testing Data :- ",y_pred.round(1))

