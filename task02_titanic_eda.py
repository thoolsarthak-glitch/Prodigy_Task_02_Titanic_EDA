from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")

OUT = Path("outputs")
DATA = Path("data")
OUT.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

# Titanic training dataset (public CSV; internet required)
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
print("Downloading Titanic dataset...")
df = pd.read_csv(url)
df.to_csv(DATA / "titanic_raw.csv", index=False)
df.columns = [c.strip().lower() for c in df.columns]

print("Original shape:", df.shape)
print("\\nMissing values before cleaning:\\n", df.isna().sum())
print("\\nDuplicate rows:", df.duplicated().sum())

# Remove exact duplicates
df = df.drop_duplicates().copy()

# Convert numeric columns
for c in ["survived", "pclass", "age", "sibsp", "parch", "fare"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Fill age with median by passenger class and sex; fallback to overall median
group_age_median = df.groupby(["pclass", "sex"])["age"].transform("median")
df["age"] = df["age"].fillna(group_age_median).fillna(df["age"].median())

# Fill Embarked with mode and Fare with median
if df["embarked"].isna().any():
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode().iloc[0])
df["fare"] = df["fare"].fillna(df["fare"].median())

# Extract useful information from Cabin before dropping the sparse raw column
df["has_cabin"] = df["cabin"].notna().astype(int)
df["deck"] = df["cabin"].astype(str).str[0]
df.loc[df["cabin"].isna(), "deck"] = "Unknown"
df = df.drop(columns=["cabin"])

# Feature engineering
df["title"] = df["name"].str.extract(r",\s*([^\.]+)\.", expand=False).fillna("Unknown").str.strip()
df["family_size"] = df["sibsp"] + df["parch"] + 1
df["is_alone"] = (df["family_size"] == 1).astype(int)
df["age_group"] = pd.cut(
    df["age"], bins=[0, 12, 18, 35, 60, np.inf],
    labels=["Child (0-12)", "Teen (13-18)", "Adult (19-35)",
            "Middle-aged (36-60)", "Senior (60+)"],
    include_lowest=True
)

df = df.dropna(subset=["survived", "pclass", "sex", "age", "fare"]).copy()
df["survived"] = df["survived"].astype(int)
df["pclass"] = df["pclass"].astype(int)
df.to_csv(DATA / "titanic_cleaned.csv", index=False)

print("\\nCleaned shape:", df.shape)
print("\\nMissing values after cleaning:\\n", df.isna().sum())
print("\\nDescriptive statistics:\\n", df[["age", "fare", "family_size"]].describe())
print(f"Overall survival rate: {df['survived'].mean()*100:.2f}%")

def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

# 1. Survival count
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="survived")
plt.title("Titanic Passenger Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Passenger count")
save_plot("01_survival_count.png")

# 2. Age distribution
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="age", bins=30, kde=True)
plt.title("Age Distribution of Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Passenger count")
save_plot("02_age_distribution.png")

# 3. Survival by sex
plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="sex", y="survived", errorbar=None)
plt.title("Survival Rate by Sex")
plt.xlabel("Sex")
plt.ylabel("Survival rate")
plt.ylim(0, 1)
save_plot("03_survival_by_sex.png")

# 4. Survival by passenger class
plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="pclass", y="survived", errorbar=None)
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger class (1 = First, 3 = Third)")
plt.ylabel("Survival rate")
plt.ylim(0, 1)
save_plot("04_survival_by_class.png")

# 5. Age by survival
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="survived", y="age")
plt.title("Age Distribution by Survival Status")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Age")
save_plot("05_age_by_survival.png")

# 6. Fare by passenger class
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="pclass", y="fare")
plt.title("Fare Distribution by Passenger Class")
plt.xlabel("Passenger class")
plt.ylabel("Fare")
save_plot("06_fare_by_class.png")

# 7. Survival by family size
plt.figure(figsize=(9, 5))
sns.barplot(data=df, x="family_size", y="survived", errorbar=None)
plt.title("Survival Rate by Family Size")
plt.xlabel("Family size")
plt.ylabel("Survival rate")
plt.ylim(0, 1)
save_plot("07_survival_by_family_size.png")

# 8. Correlation heatmap
numeric_cols = ["survived", "pclass", "age", "sibsp", "parch",
                "fare", "family_size", "is_alone", "has_cabin"]
corr = df[numeric_cols].corr(numeric_only=True)
plt.figure(figsize=(10, 7))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", center=0)
plt.title("Correlation Heatmap of Numeric Features")
save_plot("08_correlation_heatmap.png")

# 9. Survival by sex and class
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="pclass", y="survived", hue="sex", errorbar=None)
plt.title("Survival Rate by Sex and Passenger Class")
plt.xlabel("Passenger class")
plt.ylabel("Survival rate")
plt.ylim(0, 1)
save_plot("09_survival_by_sex_and_class.png")

# Outlier check: report fare outliers, but retain them because they may be genuine fares
q1, q3 = df["fare"].quantile([0.25, 0.75])
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"Fare outliers by IQR rule: {((df['fare'] < lower) | (df['fare'] > upper)).sum()}")
print("Fare outliers are retained; high fares can be valid first-class fares.")

# Encode categorical variables for downstream analysis
cat_cols = [c for c in ["sex", "embarked", "title", "deck", "age_group"] if c in df.columns]
encoded = pd.get_dummies(df, columns=cat_cols, drop_first=False, dtype=int)
encoded.to_csv(DATA / "titanic_encoded.csv", index=False)

print("\\nSURVIVAL RATE BY SEX (%):\\n", (df.groupby("sex")["survived"].mean()*100).round(2))
print("\\nSURVIVAL RATE BY CLASS (%):\\n", (df.groupby("pclass")["survived"].mean()*100).round(2))
print("\\nSURVIVAL RATE BY AGE GROUP (%):\\n", (df.groupby("age_group", observed=False)["survived"].mean()*100).round(2))
print("\\nTask 02 completed successfully.")
print("Cleaned and encoded data saved in:", DATA.resolve())
print("Charts saved in:", OUT.resolve())
