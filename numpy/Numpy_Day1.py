import numpy as np 
'''
1. Zero Dimensional Array
2. One Dimensional Array 
3. Two Dimensional Array
4. Three Dimensional Array

'''
# Zero Dimensional Array 
arr = np.array(10)

# show dimension 
print("Array Dimension:-",arr.ndim)

# one dimensional array 

arr1 = np.array([12,23,34,45,56,67])
print("Array Dimension:-",arr1.ndim)
print("Addition:-",arr1[3]+arr1[4])

# print sum of all array elements

print(np.sum(arr1))
print(np.max(arr1))
print(np.min(arr1))

sum=0
for i in arr1:
    sum+=i
print("Sum of numbers :-",sum)

A = np.array([45,34,56,67,78,89,100,20])
B = np.array([101,202,304,506,222,345,234,100])

#Scaler Operations

print(A+B)  # Broadcasting
print(A*10) 

print(np.sort(A))

# print reverse order
reverse = np.sort(A)
print(reverse[::-1])

# Slicing

print(A[:4])

# print shape- count number of elements

print("Shape:-",A.shape)

fruits = np.array(["Apple","Manago","Banana","Kiwi","Pineapple","Cherry"])

print(fruits[-1])
print(fruits[1:5:2])

# special arrays 

z= np.zeros(5)
o = np.ones(10)
f = np.full(7,10)
print(z)
print(o)
print(f)



