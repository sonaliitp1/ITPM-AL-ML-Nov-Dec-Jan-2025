import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt 

# ----------------------------
# Load Dataset
# ----------------------------
dataset = pd.read_csv("Mall_Customers.csv")

# Select Features
X = dataset.iloc[:, [3, 4]].values
# Annual Income, Spending Score

# ----------------------------
# Calculate WCSS (Elbow Method)
# ----------------------------

wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        init='k-means++',
        random_state=42,
        n_init=10
    )

    kmeans.fit(X)

    # inertia_ stores the WCSS value
    wcss.append(kmeans.inertia_)

# print("WCSS Values:")
# for i, value in enumerate(wcss, start=1):
#     print(f"K = {i} --> WCSS = {value:.2f}")

# ----------------------------
# Plot Elbow Graph
# ----------------------------

plt.figure(figsize=(8,5))

plt.plot(range(1,11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.grid(True)

plt.show()
# ----------------------------
# Train KMeans++
# ----------------------------
kmeans = KMeans(
    n_clusters=5,
    init='k-means++', #init='k-means++' Instead of choosing centroids randomly,KMeans++ chooses smart initial centroids.
    random_state=42, #random_state=42 Without it every run gives different clusters.,you always get the same output.
    n_init=10 #10 different initializations and chooses the one having the lowest WCSS.
)

clusters = kmeans.fit_predict(X) # fit() = Train the KMeans model.It finds 5 centroids
                                 #predict()=  Assign every customer to its nearest centroid.

# Add cluster column to dataset
dataset["Cluster"] = clusters # Store Cluster Number

# ----------------------------
# Display Customers in Each Cluster
# ----------------------------

for i in range(5):  #Display Cluster Data
    print("\n" + "="*60)
    print(f"Cluster {i}")
    print("="*60)

    cluster_data = dataset[dataset["Cluster"] == i] #This is called Boolean Indexing.

    print(cluster_data[[   #Prints only those columns.
        "CustomerID",
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]])

# ----------------------------
# Add New Customer
# ----------------------------

income = float(input("\nEnter Annual Income (k$): "))
score = float(input("Enter Spending Score (1-100): "))

new_customer = [[income, score]] #Create New Customer (KMeans expects a 2D array.)

cluster = kmeans.predict(new_customer)[0] # Predict Cluster KMeans calculates distance from

# Centroid 0

# Centroid 1

# Centroid 2

# Centroid 3

# Centroid 4

print("\nNew Customer belongs to Cluster:", cluster) #Show Assigned Cluster

# ----------------------------
# Display Customers of that Cluster
# ----------------------------

print("\nCustomers in the Same Cluster:\n")

print(dataset[dataset["Cluster"] == cluster][[  #Display Customers in the Same Cluster
    "CustomerID",
    "Gender",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]])