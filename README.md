# Customer-Segmentation-Project
# Customer Segmentation using K-Means Clustering
# Author: Abhishek Kumar Rajak

# 📦 Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# 📥 Step 2: Load Dataset
# Sample dataset: Mall Customer Segmentation Data (can be replaced with transactional data)
df = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mall_customers.csv")
print("Initial Data Snapshot:")
print(df.head())

# 🔍 Step 3: Explore Data
print("\nData Info:")
print(df.info())
sns.pairplot(df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']])
plt.suptitle("Customer Feature Distribution", y=1.02)
plt.show()

# 🎯 Step 4: Prepare Data
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 🤖 Step 5: Apply K-Means Clustering
kmeans = KMeans(n_clusters=5, random_state=42)
clusters = kmeans.fit_predict(X_scaled)
df['Cluster'] = clusters

# 📊 Step 6: Visualize Clusters
plt.figure(figsize=(8,6))
sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', hue='Cluster', data=df, palette='Set1')
plt.title("Customer Segments")
plt.show()

# 🧪 Step 7: Evaluate Clustering
score = silhouette_score(X_scaled, clusters)
print(f"\nSilhouette Score: {score:.2f}")

# 💾 Step 8: Save Segmented Data
df.to_csv("segmented_customers.csv", index=False)
print("\nSegmented customer data saved as 'segmented_customers.csv'")
