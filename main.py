import pandas as pd
import numpy as np

# Load dataset (UPDATED NAME)
df = pd.read_csv("user_behavior_dataset (1).csv")

# Create copy
df_new = df.copy()

# -------------------------------
# FEATURE ENGINEERING
# -------------------------------

# 1. Usage Intensity
df_new['Usage_Intensity'] = df_new['App Usage Time (min/day)'] / df_new['Screen On Time (hours/day)']

# 2. Data Usage Efficiency
df_new['Data_Per_Minute'] = df_new['Data Usage (MB/day)'] / df_new['App Usage Time (min/day)']

# 3. App Density
df_new['App_Density'] = df_new['Number of Apps Installed'] / df_new['Screen On Time (hours/day)']

# 4. Battery Drain Rate
df_new['Battery_Drain_Rate'] = df_new['Battery Drain (mAh/day)'] / df_new['Screen On Time (hours/day)']

# -------------------------------
# SAVE NEW DATASET
# -------------------------------

df_new.to_csv("enhanced_user_behavior_dataset.csv", index=False)

print("Dataset created successfully!")