import numpy as np 

# print idenity matrix 

print(np.eye(3))

# convert data type -- 

a= np.arange(1,10)
print(a)

# convert from one datatype to another datatype 

b = a.astype(float)
c = a.astype(str)
print(b)
print(c)

#concate arrays 
arr = np.array([1,2,3,4])
arr1 = np.array([4,5,6,7])
print(np.concatenate((arr,arr1)))
print(a*b)

# create 3D array 

new_array = np.array([[[1,2,3],[4,5,5],[6,7,7]],[[3,4,6],[8,9,8],[9,9,9]]])
print(new_array)
print(new_array[0][0][0])
print(new_array[1][0][2])

for i in new_array:
    for j in i:
        for k in j:
            print(k,end=" ")
        print()

# Reshaping Arrays 
# convert 1D array into 2D 
arr2 = np.arange(1,13)  
new_array1 = arr2.reshape(2,6)

# convert 1D array into 3D 

new_array2 = arr2.reshape(2,2,3)  
print(new_array1)
print(new_array2)

# convert 2D or 3D array to 1D array 

B = np.array([[3,4],[6,7]])     
oneD = B.flatten()              
oneD1 = new_array.flatten()
print(oneD)
print(oneD1)
             
# searching 

index = np.where(arr2==16)
print(index)
print(np.where(arr>30)) # if condition satisfied then print index otherwise print empty array
print(np.all(arr>10)) # if condition satisfied then print True otherwise false

# Rowwise and Columnwise addition of matrix

print(np.sum(B)) # sum of all elements 
print(np.sum(B,axis=0)) # axis=0 means columnwise sum 
print(np.sum(B,axis=1)) # axis=1 means rowwise sum


# Matrix Multiplication

matrix1 = np.array([[2,3],[4,5]])   
matrix2 = np.array([[4,5],[6,7]])   
print(np.dot(matrix1,matrix2))


arr=np.array([3,4,5,6,7,8,9,10])

filtered= arr[arr%2==0]

print(filtered)