import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

FILE_PATH = sys.argv[1] if len(sys.argv) > 1 else "train.csv"

# ---------------------------------------------------------------- 1. Load
df = pd.read_csv(FILE_PATH)
print("Shape:", df.shape)
print("\nMissing values before cleaning:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# ------------------------------------------------------------- 2. Clean
df = df.drop_duplicates()
df["Age"] = df["Age"].fillna(df["Age"].median())                 # 177 missing
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])  # 2 missing
df = df.drop(columns=["Cabin"])                                   # ~77% missing
print("\nMissing values after cleaning:", df.isnull().sum().sum())

# ----------------------------------------------------------------- 3. EDA
print("\nOverall survival rate: {:.1f}%".format(df["Survived"].mean() * 100))
print("\nSurvival rate by Sex (%):")
print((df.groupby("Sex")["Survived"].mean() * 100).round(1))
print("\nSurvival rate by Passenger Class (%):")
print((df.groupby("Pclass")["Survived"].mean() * 100).round(1))
print("\nSurvival rate by Embarked port (%):")
print((df.groupby("Embarked")["Survived"].mean() * 100).round(1))

# ------------------------------------------- 4. Main chart: Survival by Gender
plt.figure(figsize=(8, 4.5))
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.tight_layout()
plt.savefig("task2_survival_by_gender.png", dpi=150)
plt.close()

# ------------------------------------ 5. More EDA: relationships between variables
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.countplot(x="Pclass", hue="Survived", data=df, ax=axes[0, 0])
axes[0, 0].set_title("Survival by Passenger Class")

sns.histplot(data=df, x="Age", hue="Survived", bins=30, kde=True, ax=axes[0, 1])
axes[0, 1].set_title("Age Distribution by Survival")

sns.barplot(x="Pclass", y="Survived", hue="Sex", data=df, ax=axes[1, 0])
axes[1, 0].set_title("Survival Rate by Class and Gender")
axes[1, 0].set_ylabel("Survival rate")

corr = df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1, 1])
axes[1, 1].set_title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("task2_eda_overview.png", dpi=150)
plt.show()
