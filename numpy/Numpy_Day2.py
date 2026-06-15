import  numpy as np

arr = np.array([[1,2,3],[4,5,6],[7,8,9]])
print(arr)

print(arr[2])
print(arr[1][2])  

# print matrix using loop 

for i in arr:
    for j in i:
        print(j,end=" ")
    print()

# print rowwise addition

print(".........................")
for i in arr:
    sum=0
    for j in i:      
        sum+=j
        print(j,end=" ")
    print(sum)
    print()

# print max number from each row

for i in arr: 
    max=0
    for j in i: 
        if max < j:  
            max = j   
        print(j,end=" ")
    print(max) 
    print()

# creating array using arange
arr = np.arange(10,20)
arr1 = np.arange(10,20,2)
print(arr)
print(arr1)

# check data type 
print(arr.dtype)

# zeros -- 2D Array 
z = np.zeros((2,3))

print(z)
# Ones --- 2D Array 

o = np.ones((4,3))
print(o)

# full -- 2D Array
f = np.full((3,3),7)
print(f)
    
# statistical function -- std,var,mean,median,mode 

print(np.std(arr))
print(np.mean(arr))
print(np.var(arr))
print(np.median(arr))

# random functions

rarr = np.random.rand(10) # generate float values
print(rarr)

rarr1 = np.random.randint(10,100,20) # generate integer values
print(rarr1)

# generate random numbers from an array 

a = np.array([23,45,56,67,78,89,100,101,120,130])

num = np.random.choice(a) # generate single number

print(num)

# generate random new array from existing array --- shuffle

b = np.array([23,45,56,67,78,89,100,101,120,130])

np.random.shuffle(b)

print(b)

# generate the random numbers only for first time 

np.random.seed(10) #A seed is simply a starting point that NumPy uses to generate random numbers.

rarr2 = np.random.randint(50,100,10)

print(rarr2)
