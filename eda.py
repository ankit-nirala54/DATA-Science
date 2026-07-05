import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("enhanced_user_behavior_dataset.csv")

# Addiction Score
if 'Addiction_Score' not in df.columns:
    df['Addiction_Score'] = (
        0.4 * df['Screen On Time (hours/day)'] +
        0.3 * df['App Usage Time (min/day)'] +
        0.2 * df['Data Usage (MB/day)'] +
        0.1 * df['Number of Apps Installed']
    )

# Usage Intensity
if 'Usage_Intensity' not in df.columns:
    df['Usage_Intensity'] = df['App Usage Time (min/day)'] / df['Screen On Time (hours/day)']

# High Usage
if 'High_Usage' not in df.columns:
    df['High_Usage'] = df['Screen On Time (hours/day)'].apply(lambda x: 1 if x > 6 else 0)

# Age Group
if 'Age_Group' not in df.columns:
    def age_group(age):
        if age <= 20:
            return 'Teen'
        elif age <= 30:
            return 'Young Adult'
        else:
            return 'Adult'
    df['Age_Group'] = df['Age'].apply(age_group)


# 1. Screen Time Distribution
plt.figure()
sns.histplot(df['Screen On Time (hours/day)'], kde=True)
plt.title("Screen Time Distribution")
plt.show()

# 2. Screen Time vs App Usage
plt.figure()
sns.scatterplot(
    x=df['Screen On Time (hours/day)'],
    y=df['App Usage Time (min/day)']
)
plt.title("Screen Time vs App Usage")
plt.show()

# 3. Addiction Score
plt.figure()
sns.histplot(df['Addiction_Score'], kde=True)
plt.title("Addiction Score")
plt.show()

# 4. Age Group vs Screen Time
plt.figure()
sns.boxplot(
    x=df['Age_Group'],
    y=df['Screen On Time (hours/day)']
)
plt.title("Age vs Screen Time")
plt.show()

# 5. High Usage Count
plt.figure()
sns.countplot(x=df['High_Usage'])
plt.title("High Usage Users")
plt.show()

# 6. Usage Intensity
plt.figure()
sns.histplot(df['Usage_Intensity'], kde=True)
plt.title("Usage Intensity")
plt.show()

print("EDA completed successfully!")