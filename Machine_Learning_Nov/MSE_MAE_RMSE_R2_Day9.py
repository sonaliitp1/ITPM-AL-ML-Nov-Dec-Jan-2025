import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Dataset
data = pd.read_csv("employee_salary.csv")

# Display first five rows
print(data.head())

# Encode Categorical Feature
le = LabelEncoder()
data["EducationLevel"] = le.fit_transform(data["EducationLevel"])

# Input Features
X = data[[
    "Age",
    "YearsExperience",
    "EducationLevel",
    "Certification",
    "ProjectsCompleted",
    "WorkingHoursPerWeek"
]]

# Target Variable
Y = data["Salary"]

# Split Dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, Y_train)

# Predict
Y_pred = model.predict(X_test)

# Evaluation Metrics
mae = mean_absolute_error(Y_test, Y_pred)
mse = mean_squared_error(Y_test, Y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(Y_test, Y_pred)

print("\nModel Performance")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# New Prediction
new_employee = pd.DataFrame({
    "Age":[30],
    "YearsExperience":[8],
    "EducationLevel":[le.transform(["Master"])[0]],
    "Certification":[1],
    "ProjectsCompleted":[10],
    "WorkingHoursPerWeek":[45]
})

predicted_salary = model.predict(new_employee)

print("\nPredicted Salary = ₹{:.2f}".format(predicted_salary[0]))


'''
MAE - On average, the model's salary prediction differs from the actual salary by approximately ₹714.45.

The average prediction error is about ₹714, which is less than 1% of an ₹80,000 salary. This indicates high prediction accuracy.

Suppose an employee's actual salary is

₹80,000

The model may predict approximately

₹79,286

or

₹80,714
_________________________________________

MSE -
The value 1,042,910 does not mean your prediction is wrong by over one million rupees. It is large because the errors are squared to penalize larger mistakes more heavily.

_______________________________________________
RMSE -

On average, the predicted salary differs from the actual salary by approximately ₹1,021.

Suppose the actual salary is

₹75,000

The prediction might be around

₹73,979

___________________________________________________________
R² Score (Coefficient of Determination)
R² = 0.999577

The R² score ranges from 0 to 1.

1 → Perfect predictions
0 → Model explains none of the variation in the data
Less than 0 → Worse than simply predicting the average value
Interpretation

An R² score of 0.999577 means:

The model explains approximately 99.96% of the variation in employee salaries using the selected features.

Only about 0.04% of the variation remains unexplained.



'''