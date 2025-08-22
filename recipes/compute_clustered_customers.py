import dataiku

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset from Dataiku
df = dataiku.Dataset("Mall_Customers_Data_Set").get_dataframe()

# Select relevant features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply KMeans clustering
kmeans = KMeans(n_clusters=5, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Write output back to Dataiku
output = dataiku.Dataset("clustered_customers")
output.write_with_schema(df)
