import pandas as pd 
import numpy as np

employee ={
    "empid":[1,2,3,4,5],
    "ename":["Karan","Anushka","Soham","Raj","Khushi"],
    "salary":[34000,56789,89000,50999,22000],
    "deptno":[10,20,30,10,10],
    "role":["Admin","Developer","Developer","Manager","Counselor"]
}
# create dataframe

df = pd.DataFrame(employee)

# print(df)

# # show structure

# print(df.info())

# # show statitical information

# print(df.describe())

# # Show number of rows and colums

# print(df.shape)

# selecting columns 

print(df["ename"])

# selecting multiple columns

print(df[["ename","deptno","salary"]])

# select conditional based info from dataframe

# select those info whose salary > 60000

print(df[df["salary"]>60000]["ename"])

# select deleveloper role records

print(df[df["role"]=="Developer"])

# matching 2 or more condition

print(df[(df["role"]=="Developer")&(df["salary"]>60000)])

# loc (select single row)

print(df.loc[0])

# select multiple rows 

print(df.loc[[0,2,3]])

# select row num 0 show only name 

print(df.loc[0,"ename"])

print(df.loc[3,"role"])

# update specific value in dataframe

df.loc[1,"role"] = "Programmer"

print(df)

# add 10000 amount on each salary

df["salary"] = df["salary"]+10000

print(df)

# create new column from existing columns

df["bonus"]=10/100*df["salary"]

print(df)

cities= ["Pune","Mumbai","Nashik","Nagpur","Pune"]
cities = np.array(["Pune","Mumbai","Nashik","Nagpur","Pune"])

df["city"] = np.random.choice(cities,len(df))

print(df)







