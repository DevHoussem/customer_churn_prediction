import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

base_dir = Path(__file__).resolve().parents[1]
# Dataset path
file_path = base_dir / "data" / "raw" / "Customer-Churn.csv"
# Read CSV
df =pd.read_csv(file_path)
#general informations
print("\ndataset dimension")
print("rows:", df.shape[0], "columns:", df.shape[1])
#print first 5 rows
print("\nfirst 5 rows")
print(df.head())
#print columns names
print("\ncolumns names")
print(df.columns)
#data types
print("\ndata types")
print(df.dtypes)
#dataset information
print("\ndataset information")
print(df.info())
#missing values
print("\nmissing values")   
print(df.isnull().sum())
#duplicated values
print("\nduplicated values")
print(df.duplicated().sum())
#statical summary
print("\nstatistical summary")
print(df.describe())
#categorical columns
categorical_columns = df.select_dtypes(include=['object']).columns
print("\ncategorical columns")
print(categorical_columns)
#numerical columns
numerical_columns = df.select_dtypes(include="number").columns
print("\nnumerical columns")
print(numerical_columns)
#chrun distribution
print("\nChurn distribution")
if "churn" in df.columns:
    churn_counts = df["churn"].value_counts()
    print(churn_counts)
#unique values
print("\nunique values per column")
for column in df.columns:
    print(column,":",df[column].nunique())
#visualize customer churn
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("number of customers")
plt.show()