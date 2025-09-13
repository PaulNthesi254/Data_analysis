
#  Data Loading, Analysis, and Visualization


# Importing libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris


#  Load and Explore Dataset


try:
    # Load the Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame
    df['species'] = df['target'].map(dict(enumerate(iris.target_names)))  # add species column

    # Display first few rows
    print("First 5 rows of the dataset:")
    print(df.head())

    # Check data types and missing values
    print("\nDataset Info:")
    print(df.info())

    print("\nMissing Values per Column:")
    print(df.isnull().sum())

    # Since Iris dataset has no missing values, no cleaning required
    # (but here’s how you would handle it)
    # df.fillna(df.mean(), inplace=True)

except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print("An error occurred:", e)

#  Basic Data Analysis

print("\nBasic Statistics of Numerical Columns:")
print(df.describe())

# Group by species and compute mean of numerical columns
group_means = df.groupby("species").mean()
print("\nMean values per species:")
print(group_means)

# Simple finding
print("\nObservation: Iris-virginica generally has the largest petal length and width.")


#  Data Visualization


# 1. Line Chart – using sepal length as an example
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Line Chart: Sepal Length Trend")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart – average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, estimator="mean", palette="Set2")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram – distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, color="purple", alpha=0.7, edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot – sepal length vs petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="Set1")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
