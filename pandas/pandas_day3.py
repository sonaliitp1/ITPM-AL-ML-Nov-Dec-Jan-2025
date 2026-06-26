import pandas as pd 
import numpy as np

employee ={
    "empid":[1,2,3,4,5],
    "ename":["Karan","Anushka","Soham","Raj","Khushi"],
    "salary":[34000,56789,89000,50999,22000],
    "deptno":[10,20,30,10,10],
    "role":["Admin","Developer","Developer","Manager","Counselor"]
}

df = pd.DataFrame(employee)

print(df)

# iloc method (fetch row and columns information)

print(df.iloc[1,2])

print(df.iloc[:,2])

print(df.iloc[1:4])

print(df.iloc[1:4,1:4])

# select last row

print(df.iloc[-1])

print(df.iloc[1:4:2])


data = {
    "name":['A','B','C','D','E','F','G'],
    "marks":[67,np.nan,78,np.nan,90,99,np.nan], 
    "city":["Pune",np.nan,"Nashik","Sangli",np.nan,"Pune","Pune"]
}

df1 = pd.DataFrame(data)

print(df1)

# find out null values count

print(df1.isnull().sum())

# fill all null values with 0 

# df1["marks"] = df1["marks"].fillna(0)

# print(df1.isnull().sum())

# print(df1)

# fill na values using mean -- numerical values

# df1["marks"] = df1["marks"].fillna(df1["marks"].mean())

# print(df1.isnull().sum())

print(df1)

# fill na values using median --- 

# df1["marks"] = df1["marks"].fillna(df1["marks"].median())

# print(df1)

# fill na values using mode  

# df1["city"] = df1["city"].fillna(df1["city"].mode()[0])

# print(df1)

# fill na values using ffill -- (forward filling) 

# df1["marks"] = df1["marks"].fillna(df1["marks"].ffill())

# print(df1)

# fill na values using bfill -- (Backward filling) 

df1["marks"] = df1["marks"].fillna(df1["marks"].bfill())

print(df1)

