import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data = {
    "Student": ["Amit", "Neha", "Rahul", "Sneha", "Ravi", "Pooja", "Karan", "Anjali"],
    "Math": [85, 90, 78, 92, 70, 88, 95, 60],
    "Science": [80, 85, 75, 95, 65, 90, 98, 70],
    "English": [75, 88, 72, 90, 60, 85, 92, 65]
}

df = pd.DataFrame(data)
print(df)
df["Total"] = df[["Math", "Science", "English"]].sum(axis=1)
df["Percentage"] = df["Total"] / 3


def assign_grade(percentage):
    if percentage >= 90:
        return "A+"
    elif percentage >= 80:
        return "A"
    elif percentage >= 70:
        return "B"
    elif percentage >= 60:
        return "C"
    else:
        return "Fail"

df["Grade"] = df["Percentage"].apply(assign_grade)

print(df)
sns.scatterplot(x="Math", y="Science", hue="Grade", data=df)
plt.title("Math vs Science")
plt.show()

corr = df[["Math", "Science", "English", "Percentage"]].corr()

sns.heatmap(corr, annot=True)
plt.title("Correlation Matrix")
plt.show()