import pandas as pd 

df = pd.read_csv("titanic.csv")
print(df)

# check how many null values in titanic dataset

print(df.isnull().sum())

# fill na values of age column uisng mean


# drop column

df.drop("deck",axis=1,inplace=True)

print(df.isnull().sum()) 

# print those passengers data whose class =="Third"

# display first 3 rows passengers data 

# display only male passengers data
# display male passengers but class should be Third 
# display all passengers whose age is greater than 20 and less than 30 
# display all passengers whose fare is below 30
# display all passengers who is survied 
# display only woman's passengers data
# change each passengers age  - age increase by 10
# add new colunm name as "discount" and add discount based on age and fare(age+fare)
# show alternate rows and print only class cloumn
# display rows from 3 to 10 and column from 3 to 5

