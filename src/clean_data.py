import pandas as pd
from pathlib import Path
#prepare input and output file then load the dataset
base_dir = Path(__file__).resolve().parents[1]
input_file = base_dir / "data" / "raw" / "Customer-Churn.csv"
output_file = base_dir / "data" / "processed" / "telco_churn_clean.csv"
df = pd.read_csv(input_file)
test=True
print("\noriginal dataset dimension")
print("rows:", df.shape[0], "columns:", df.shape[1])
#remove unnecessary spaces from columns names and text values
df.columns = df.columns.str.strip()
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip()
#convert total charges from str to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"],errors="coerce")
print("\nTotalCharges type after conversion:",df["TotalCharges"].dtype)
#identify missing values
print("\nMissing values before treatment:")
print(df.isnull().sum())
print("\nRows with missing TotalCharges:")
print(df[df["TotalCharges"].isnull()][["customerID","tenure","TotalCharges"]])
#handle them
condition=((df["tenure"] == 0) &(df["TotalCharges"].isnull()))
df.loc[condition, "TotalCharges"] = 0
if df["TotalCharges"].isnull().sum() > 0:
    print("WARNING: Some TotalCharges values still need investigation.")
    test=False
#check and remove duplicates 
print("\nremove duplicates:")
df = df.drop_duplicates()
print(df.duplicated().sum())
#validates churn values
print("\nChurn values:")
print(df["Churn"].value_counts(dropna=False))
#check if there is a vlues different than yes or no
churn__values={"Yes","No"}
if set(df["Churn"].dropna().unique()).issubset(churn__values)==False:
    print("Unexpected values found in Churn")
    test=False
#final data quality check
print("\nFinal data quality check:")
print("\nResult dataset shape",df.shape)
print("\nresult dataset tyypes:",df.dtypes)
print("\nMissing values:", df.isnull().sum())
print("\nDuplicates:", df.duplicated().sum())
#save result dataset
if test==True:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    print("\nClean dataset saved successfully!")
    print("File location:", output_file)
else:
    print("there is something wrong with handling values problems")