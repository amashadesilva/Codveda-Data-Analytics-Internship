import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("Level1_Output", exist_ok=True)
os.makedirs("Level1_Output/Visualizations", exist_ok=True)

df = pd.read_csv("1) iris.csv")

print("\nORIGINAL DATASET :")
print(df.head())

print("\nDATASET INFORMATION :")
df.info()

print("\nDATASET SHAPE :")
print(df.shape)

print("\nSUMMARY STATISTICS :")
print(df.describe())

print("\nTASK 1: DATA CLEANING :")

print("\nMissing Values Before Cleaning :")
print(df.isnull().sum())

numerical_columns = df.select_dtypes(include='number').columns

for column in numerical_columns:
    df[column] = df[column].fillna(df[column].median())

categorical_columns = df.select_dtypes(include='object').columns

for column in categorical_columns:
    if df[column].isnull().any() and not df[column].mode().empty:
        df[column] = df[column].fillna(df[column].mode()[0])

print("\nDuplicates Before Cleaning :")
print(df.duplicated().sum())

df = df.drop_duplicates().copy()

print("\nDuplicates After Cleaning :")
print(df.duplicated().sum())

if 'species' in df.columns:
    df['species'] = df['species'].str.strip().str.lower()

print("\nMissing Values After Cleaning :")
print(df.isnull().sum())

df.to_csv("Cleaned_iris.csv", index=False)

print("\nCleaned dataset saved successfully!")




print("\nTASK 2: EXPLORATORY DATA ANALYSIS")

print("\nMean:")
print(df.select_dtypes(include='number').mean())

print("\nMedian:")
print(df.select_dtypes(include='number').median())

print("\nMode:")
print(df.mode().iloc[0])

print("\nStandard Deviation:")
print(df.select_dtypes(include='number').std())

print("\nComplete Statistical Summary:")
print(df.describe())

print("\nSpecies Counts:")
print(df['species'].value_counts())

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x='sepal_length',
    bins=10,
    kde=True
)

plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    "Level1_Output_01_Histogram.png",
    dpi=300
)

plt.show()

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x='species',
    y='sepal_length'
)

plt.title("Sepal Length Distribution by Species")
plt.xlabel("Species")
plt.ylabel("Sepal Length (cm)")
plt.tight_layout()

plt.savefig(
    "Level1_Output_02_Boxplot.png",
    dpi=300
)

plt.show()

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x='petal_length',
    y='petal_width',
    hue='species',
    s=70
)

plt.title("Petal Length vs Petal Width")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend(title="Species")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "Level1_Output_03_Scatterplot.png",
    dpi=300
)

plt.show()

correlation = df.select_dtypes(include='number').corr()

print("\nCorrelation Matrix:")
print(correlation)

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5
)

plt.title("Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    "Level1_Output/Visualizations/04_Correlation_Heatmap.png",
    dpi=300
)

plt.show()



print("\nTASK 3: BASIC DATA VISUALIZATION")

species_counts = df['species'].value_counts()

plt.figure(figsize=(8, 5))

sns.barplot(
    x=species_counts.index,
    y=species_counts.values
)

plt.title("Number of Flowers by Species")
plt.xlabel("Species")
plt.ylabel("Number of Flowers")
plt.tight_layout()

plt.savefig(
    "Level1_Output/Visualizations/05_Bar_Plot.png",
    dpi=300
)

plt.show()

average_sepal = df.groupby('species')['sepal_length'].mean()

plt.figure(figsize=(8, 5))

plt.plot(
    average_sepal.index,
    average_sepal.values,
    marker='o',
    linestyle='--'
)

plt.title("Average Sepal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Sepal Length (cm)")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "Level1_Output/Visualizations/06_Line_Chart.png",
    dpi=300
)

plt.show()

print("\nFINAL DATASET VALIDATION")

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nRemaining Duplicates:")
print(df.duplicated().sum())

print("\nFinal Dataset Information:")
df.info()

df.to_csv(
    "Level1_Output/Cleaned_iris.csv",
    index=False
)

print("LEVEL 1 ANALYSIS COMPLETED SUCCESSFULLY!")

