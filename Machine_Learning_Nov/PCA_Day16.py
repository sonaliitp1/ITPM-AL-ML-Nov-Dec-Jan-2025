# Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# --------------------------------------------------
# Step 1: Create Dataset
# --------------------------------------------------

data = {
    "Math": [90, 80, 70, 60, 50],
    "Physics": [85, 75, 65, 55, 45],
    "Chemistry": [88, 78, 68, 58, 48],
    "Biology": [80, 70, 60, 50, 40],
    "English": [75, 65, 55, 45, 35]
}


df = pd.DataFrame(data)

print("Original Dataset:")
print(df)


# --------------------------------------------------
# Step 2: Check Dataset Shape
# --------------------------------------------------

print("\nOriginal Shape:")
print(df.shape)


# Output:
# (5,5)
# 5 records and 5 features


# --------------------------------------------------
# Step 3: Standardize Data
# --------------------------------------------------

scaler = StandardScaler()

scaled_data = scaler.fit_transform(df)


print("\nStandardized Data:")
print(scaled_data)



# --------------------------------------------------
# Step 4: Apply PCA
# Reduce 5 Features into 2 Features
# --------------------------------------------------

pca = PCA(n_components=2)


principal_components = pca.fit_transform(
    scaled_data
)


# --------------------------------------------------
# Step 5: Create PCA DataFrame
# --------------------------------------------------

pca_df = pd.DataFrame(
    principal_components,
    columns=[
        "Principal_Component_1",
        "Principal_Component_2"
    ]
)


print("\nAfter PCA Transformation:")
print(pca_df)


# --------------------------------------------------
# Step 6: Check New Shape
# --------------------------------------------------

print("\nNew Shape After PCA:")
print(pca_df.shape)



# --------------------------------------------------
# Step 7: Explained Variance Ratio
# --------------------------------------------------

variance = pca.explained_variance_ratio_


print("\nExplained Variance Ratio:")
print(variance)


print("\nTotal Information Retained:")
print(sum(variance) * 100, "%")



# --------------------------------------------------
# Step 8: PCA Visualization
# --------------------------------------------------

plt.figure(figsize=(8,5))


plt.scatter(
    pca_df["Principal_Component_1"],
    pca_df["Principal_Component_2"]
)


for i in range(len(pca_df)):

    plt.text(
        pca_df.iloc[i,0],
        pca_df.iloc[i,1],
        f"Student {i+1}"
    )


plt.xlabel("Principal Component 1")

plt.ylabel("Principal Component 2")

plt.title("PCA Visualization")

plt.grid()

plt.show()


