import pandas as pd 

ser = pd.Series([10,20,30,40,50],index=[0,1,2,3,4])
print(ser)

ser1 = pd.Series(["A","B","C","D"],index=["a","b","c","d"])
print(ser1)

print(ser[2])
print(ser1['c'])
print(ser1[['a','b','c']])

fruits =["Banana","Mango","Orange","Kiwi"]
# create series using list
ser2 = pd.Series(fruits)
print(ser2)

data ={
    "name":["Raj","Rohan","Priya","Amol","Amit"],
    "age":[20,21,22,23,24],
    "city":["Pune","Mumbai","Nashik","Pune","Bangalore"],
 }
# create dataframe using dictionary
df = pd.DataFrame(data)

# print dataframe
print(df)

# print specific columns data
print(df["name"])
print(df["age"])

df1 = pd.DataFrame({
    "marks":[78,89,99,100],
    "stream":["BCA","BBA","MCA","MCA"]
},index=['a','b','c','d'])

print(df1)

# create dataframe from csv file 
df2 = pd.read_csv("student.csv")
print(df2)

# from dataframe to CSV file
df2.to_csv("output.csv",index=False)

# create dataframe from json file 
df3 = pd.read_json("employee.json")
print(df3)

# from dataframe to Json file 
df3.to_json("output.json",indent=4)

# create dataframe from excel file

df4 = pd.read_excel("Book1.xlsx")
print(df4)

