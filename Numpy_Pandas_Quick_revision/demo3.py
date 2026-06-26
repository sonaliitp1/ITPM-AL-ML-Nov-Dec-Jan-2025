import pandas as pd
import numpy as np

np.random.seed(42)

students = ["Amit", "Sneha", "Raj", "Pooja", "Karan", "Neha", "Arjun", "Meena"]

data = {
    "Name": students,
    "Batch": ["A", "A", "B", "B", "A", "B", "A", "B"],
    "Math": np.random.randint(40, 100, 8),
    "Science": np.random.randint(40, 100, 8),
    "English": np.random.randint(40, 100, 8),
    "Attendance (%)": np.random.randint(60, 100, 8)
}

df = pd.DataFrame(data)
print(df)

# Performance Calculation
# Total & Percentage

df["Total"] = df[["Math", "Science", "English"]].sum(axis=1)
df["Percentage"] = df["Total"] / 3

print(df)

# # Grade Assignment
def grade(p):
    return np.where(p >= 85, "A",
           np.where(p >= 70, "B",
           np.where(p >= 50, "C", "Fail")))

df["Grade"] = grade(df["Percentage"])
print(df)

# Top Performers

topper = df.loc[df["Percentage"].idxmax()]
top3 = df.sort_values(by="Percentage", ascending=False).head(3)

print("Topper:\n", topper)
print("\nTop 3 Students:\n", top3)

# # Weak Students
weak_students = df[df["Percentage"] < 55]
print("\nStudents needing attention:\n", weak_students)

# # Subject-wise Analysis

subject_avg = np.mean(df[["Math", "Science", "English"]], axis=0)

print("\nSubject-wise Average:")
print(subject_avg)

# # Batch Performance Comparison
batch_performance = df.groupby("Batch")["Percentage"].mean()
print("\nBatch Performance:\n", batch_performance)

#  Attendance vs Performance (Correlation)

correlation = df["Attendance (%)"].corr(df["Percentage"])
print("\nAttendance vs Performance Correlation:", correlation)


print("\nClass Average:", df["Percentage"].mean())
print("Highest Score:", df["Total"].max())
print("Lowest Score:", df["Total"].min())

# # Visualization
import matplotlib.pyplot as plt

# # Student performance
plt.bar(df["Name"], df["Percentage"])
plt.title("Student Performance")
plt.show()

