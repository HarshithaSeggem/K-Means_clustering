import pandas as pd
import pickle

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("StudentsPerformance.csv")

# Select features
X = data[[
    'math score',
    'reading score',
    'writing score'
]]

# Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Train KMeans
kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

kmeans.fit(X_scaled)

# Save scaler
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Save model
with open("kmeans.pkl", "wb") as f:
    pickle.dump(kmeans, f)

print("Model saved successfully!")