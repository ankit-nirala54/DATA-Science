import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns



#“K-Means is an unsupervised machine learning algorithm used to group similar data points.”





df = pd.read_csv("enhanced_user_behavior_dataset.csv")


if 'Addiction_Score' not in df.columns:
    df['Addiction_Score'] = (
        0.4 * df['Screen On Time (hours/day)'] +
        0.3 * df['App Usage Time (min/day)'] +
        0.2 * df['Data Usage (MB/day)'] +
        0.1 * df['Number of Apps Installed']
    )

if 'Usage_Intensity' not in df.columns:
    df['Usage_Intensity'] = df['App Usage Time (min/day)'] / df['Screen On Time (hours/day)']

if 'High_Usage' not in df.columns:
    df['High_Usage'] = df['Screen On Time (hours/day)'].apply(lambda x: 1 if x > 6 else 0)

if 'Age_Group' not in df.columns:
    def age_group(age):
        if age <= 20:
            return 'Teen'
        elif age <= 30:
            return 'Young Adult'
        else:
            return 'Adult'
    df['Age_Group'] = df['Age'].apply(age_group)

# -------------------------------
# SELECT FEATURES FOR CLUSTERING
# -------------------------------
features = df[[
    'Screen On Time (hours/day)',
    'App Usage Time (min/day)',
    'Addiction_Score',
    'Usage_Intensity'
]]

# -------------------------------
# SCALE DATA
# -------------------------------
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# -------------------------------
# APPLY K-MEANS
# -------------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(scaled_features)

# -------------------------------
# LABEL CLUSTERS
# -------------------------------
cluster_map = {
    0: 'Focused',
    1: 'Moderate',
    2: 'Addicted'
}

df['User_Type'] = df['Cluster'].map(cluster_map)

# -------------------------------
# VISUALIZATION: CLUSTER SCATTER
# -------------------------------
plt.figure()
plt.scatter(
    df['Screen On Time (hours/day)'],
    df['Addiction_Score'],
    c=df['Cluster']
)
plt.xlabel("Screen Time")
plt.ylabel("Addiction Score")
plt.title("User Clustering")
plt.show()

# -------------------------------
# CLUSTER ANALYSIS
# -------------------------------
cluster_summary = df.groupby('User_Type')[[
    'Screen On Time (hours/day)',
    'App Usage Time (min/day)',
    'Addiction_Score',
    'Usage_Intensity'
]].mean()

print("\nCluster Summary:\n")
print(cluster_summary)

# -------------------------------
# VISUALIZE CLUSTER COMPARISON
# -------------------------------
cluster_summary.plot(kind='bar', figsize=(10,6))
plt.title("Behavior Comparison Across User Types")
plt.ylabel("Average Values")
plt.xticks(rotation=0)
plt.show()

# -------------------------------
# ADDITIONAL VISUAL
# -------------------------------
plt.figure()
sns.boxplot(x=df['User_Type'], y=df['Addiction_Score'])
plt.title("Addiction Score by User Type")
plt.show()

# -------------------------------
# SAVE FINAL DATASET
# -------------------------------
df.to_csv("final_user_dataset_with_clusters.csv", index=False)

print("\nClustering and Analysis Completed Successfully!")