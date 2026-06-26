import pandas as pd

df = pd.read_csv("iris.csv")

x = df.iloc[:,0:4]
y = df.iloc[:,-1]

print(x)
print("____________________________________-")
print(y)

bankaccount ={
    "cust_id":[1122,2345,6677,8843,8899,1122],
    "cust_name":["John","Martin","Scott","Joe","Harry","John"],
    "balance":[56000,78000,99000,23456,48976,56000],
    "acct_type":["saving","current","saving","current","saving","saving"],
    "city":["Pune","Mumbai","Nashik","Pune","Nashik","Pune"]

}
data = pd.DataFrame(bankaccount)

print(data)

# acctount type ="saving"

print(data[data["acct_type"]=="saving"])

# drop single column

# data.drop("balance",axis=1, inplace=True)

# drop multiple columns 

#data.drop(["cust_name","acct_type"],axis=1,inplace=True)

# display first 5 rows 

# print(df.head())

# display last 5 rows 

# print(df.tail())

# print(df.shape)

# sorting values 

# print(data.sort_values("cust_id",ascending=False))

# aggregate functions -- count,min,sum,max,avg

# print loweset balance

print("Min:- ",data["balance"].min())
print("Max - ",data["balance"].max())
print("Average :-",data["balance"].mean())
print("Count:-", data["balance"].count())
print("Sum :-", data["balance"].sum())

# acct_type wise balance sum 
print(data.groupby("acct_type")["balance"].sum())

# city wise balance sum 
print("City wise Sum :-")
print(data.groupby("city")["balance"].sum())
print("------------------------------------")
print("City wise Max :-")
print(data.groupby("city")["balance"].max())
print("------------------------------------")
print("City wise Min :-")
print(data.groupby("city")["balance"].min())
print("------------------------------------")
print("City wise Average :-")
print(data.groupby("city")["balance"].mean())
print("------------------------------------")
print("City wise count :-")
print(data.groupby("city")["cust_id"].count())

print(data.duplicated().sum())
data = data.drop_duplicates()
print(data)

# Q1 = df['salary'].quantile(0.25)
# Q3 = df['salary'].quantile(0.75)

# IQR = Q3 - Q1

# lower = Q1 - 1.5 * IQR
# upper = Q3 + 1.5 * IQR

# outliers = df[(df['salary'] < lower) | (df['salary'] > upper')]




Matplotlib and Seaborn  -- Data Anlyastics

 