import streamlit as st
import pandas as pd
import pickle

# Page configuration
st.set_page_config(
    page_title="Student Performance Segmentation",
    layout="centered"
)

# Title
st.title("🎓 Student Performance Segmentation")

st.write(
    "Predict student category using K-Means clustering"
)

# Load dataset
data = pd.read_csv("StudentsPerformance.csv")

# Load scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load model
with open("kmeans.pkl", "rb") as f:
    kmeans = pickle.load(f)

# Feature columns
X = data[[
    'math score',
    'reading score',
    'writing score'
]]

# Scale existing data
X_scaled = scaler.transform(X)

# Predict clusters
data['group'] = kmeans.predict(X_scaled)

# Cluster means
cluster_means = data.groupby('group')[
    [
        'math score',
        'reading score',
        'writing score'
    ]
].mean()

# Sort clusters
sorted_clusters = cluster_means.mean(
    axis=1
).sort_values()

# Label mapping
mapping = {}

mapping[sorted_clusters.index[0]] = "Risk"

mapping[sorted_clusters.index[1]] = "Average"

mapping[sorted_clusters.index[2]] = "Topper"

# Inputs
st.subheader("Enter Student Scores")

math = st.slider(
    "Math Score",
    0,
    100,
    50
)

reading = st.slider(
    "Reading Score",
    0,
    100,
    50
)

writing = st.slider(
    "Writing Score",
    0,
    100,
    50
)

# Prediction
if st.button("Predict"):

    sample = [[
        math,
        reading,
        writing
    ]]

    # Scale input
    sample_scaled = scaler.transform(sample)

    # Predict cluster
    cluster = kmeans.predict(
        sample_scaled
    )[0]

    # Get label
    result = mapping[cluster]

    # Display result
    st.success(
        f"Student Category: {result}"
    )

    # Additional feedback
    if result == "Topper":
        st.balloons()
        st.write(
            "Excellent academic performance!"
        )

    elif result == "Average":
        st.warning(
            "Student has average performance."
        )

    else:
        st.error(
            "Student may need academic improvement."
        )