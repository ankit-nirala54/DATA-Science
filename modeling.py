import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -------------------------------
# PROJECT HEADER (YOUR DETAILS)
# -------------------------------
print("\n======================================")
print(" Digital Addiction & Focus Tracker ")
print("======================================")
print(" Name       : Ankit Nirala")
print(" Section    : 1CSE25")
print(" Roll No    : 25SCS1003003098")
print(" University : IILM UNIVERSITY")
print("======================================\n")

# -------------------------------
# LOAD DATASET
# -------------------------------
print("Loading dataset...\n")
df = pd.read_csv("enhanced_user_behavior_dataset.csv")

print("Dataset Loaded Successfully!")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# -------------------------------
# FEATURE ENGINEERING
# -------------------------------
print("\nCreating Features...\n")

if 'Addiction_Score' not in df.columns:
    df['Addiction_Score'] = (
        0.4 * df['Screen On Time (hours/day)'] +
        0.3 * df['App Usage Time (min/day)'] +
        0.2 * df['Data Usage (MB/day)'] +
        0.1 * df['Number of Apps Installed']
    )
    print("Addiction Score created")

if 'Usage_Intensity' not in df.columns:
    df['Usage_Intensity'] = df['App Usage Time (min/day)'] / df['Screen On Time (hours/day)']
    print("Usage Intensity created")

# -------------------------------
# SELECT FEATURES
# -------------------------------
print("\nSelecting Features for Model...\n")

features = df[[
    'Screen On Time (hours/day)',
    'App Usage Time (min/day)',
    'Addiction_Score',
    'Usage_Intensity'
]]

print("Features Selected:")
print(features.columns.tolist())

# -------------------------------
# SCALING
# -------------------------------
print("\nApplying Standard Scaling...\n")

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

print("Scaling Completed")

# -------------------------------
# MODEL BUILDING
# -------------------------------
print("\nApplying K-Means Clustering...\n")

kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(scaled_features)

print("Clustering Completed")

# -------------------------------
# LABEL CLUSTERS
# -------------------------------
cluster_map = {
    0: 'Focused',
    1: 'Moderate',
    2: 'Addicted'
}

df['User_Type'] = df['Cluster'].map(cluster_map)

print("\nCluster Distribution:")
print(df['User_Type'].value_counts())

# -------------------------------
# CLUSTER ANALYSIS
# -------------------------------
print("\nCluster Analysis:\n")

cluster_summary = df.groupby('User_Type')[[
    'Screen On Time (hours/day)',
    'App Usage Time (min/day)',
    'Addiction_Score',
    'Usage_Intensity'
]].mean()

print(cluster_summary)

# -------------------------------
# GRAPHS WITH EXPLANATION
# -------------------------------

print("\nGraph 1: Screen Time Distribution")
print("Insight: Most users have moderate screen time, but some show very high usage.\n")

plt.figure()
sns.histplot(df['Screen On Time (hours/day)'], kde=True)
plt.title("Screen Time Distribution")
plt.show()

print("\nGraph 2: Screen Time vs App Usage")
print("Insight: Strong positive relationship → higher screen time means higher app usage.\n")

plt.figure()
sns.scatterplot(
    x=df['Screen On Time (hours/day)'],
    y=df['App Usage Time (min/day)']
)
plt.title("Screen Time vs App Usage")
plt.show()

print("\nGraph 3: Addiction Score Distribution")
print("Insight: Some users have very high addiction scores → potential risk.\n")

plt.figure()
sns.histplot(df['Addiction_Score'], kde=True)
plt.title("Addiction Score Distribution")
plt.show()

print("\nGraph 4: Clustering Result")
print("Insight: Users are grouped into Focused, Moderate, and Addicted.\n")

plt.figure()
sns.scatterplot(
    x=df['Screen On Time (hours/day)'],
    y=df['Addiction_Score'],
    hue=df['User_Type']
)
plt.title("User Clustering")
plt.show()

print("\nGraph 5: Cluster Comparison")
print("Insight: Addicted users show highest values in all behavioral metrics.\n")

cluster_summary.plot(kind='bar', figsize=(10,6))
plt.title("Behavior Comparison Across User Types")
plt.xticks(rotation=0)
plt.show()

# -------------------------------
# SAVE FINAL DATA
# -------------------------------
df.to_csv("final_user_dataset_with_clusters.csv", index=False)

print("\nFinal dataset saved successfully!")
print("\nModel Execution Completed Successfully!\n")