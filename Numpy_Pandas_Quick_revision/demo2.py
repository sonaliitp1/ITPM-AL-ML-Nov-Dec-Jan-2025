''' Problem Statement :- 
Student Grades Analyzer
Analyze student marks to:
Calculate total & percentage
Assign grades
Find toppers & subject-wise performance
Visualize insights'''

import pandas as pd
import numpy as np

data = {
    "Name": ["Amit", "Sneha", "Raj", "Pooja", "Karan"],
    "Math": [78, 85, 62, 90, 55],
    "Science": [82, 88, 58, 91, 60],
    "English": [75, 92, 65, 89, 58]
}

df = pd.DataFrame(data)
print(df)

print("Percentage And Total:-")

print(df[(df["Math"]>70) & (df["Science"] > 70)])
#print(df.loc[(df["Math"]>70) & (df["Science"] > 70)],"Math","Science")
# df["sorted_names"] = df["Name"].sort_values()
# print(df)


# # Calculate Total & Percentage
df["Total"] = df[["Math", "Science", "English"]].sum(axis=1)
df["Percentage"] = df["Total"] / 3

print(df)

# Assign Grades
def assign_grade(p):
    if p >= 85:
        return "A"
    elif p >= 70:
        return "B"
    elif p >= 50:
        return "C"
    else:
        return "Fail"

df["Grade"] = df["Percentage"].apply(assign_grade)

# #  Step 3: Find Topper
topper = df.loc[df["Percentage"].idxmax()]
print("Topper:\n", topper)

# # Subject-wise Average using NumPy
avg_marks = np.mean(df[["Math", "Science", "English"]], axis=0)
print("Average Marks:\n", avg_marks)
# # Insights
print("Class Average:", df["Percentage"].mean())
print("Highest Marks:", df["Total"].max())
print("Lowest Marks:", df["Total"].min())
# # # Visualization
import matplotlib.pyplot as plt
# # Bar chart for total marks
plt.bar(df["Name"], df["Total"])
plt.title("Student Total Marks")
plt.xlabel("Students")
plt.ylabel("Marks")
plt.show()

# # # Histogram for percentage
plt.hist(df["Percentage"])
plt.title("Percentage Distribution")
plt.show()