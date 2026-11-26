import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
#prepare input file and load the cleaned dataset
base_dir = Path(__file__).resolve().parents[1]
file_path = base_dir / "data" / "processed" / "telco_churn_clean.csv"
df = pd.read_csv(file_path)
output_dir = base_dir / "screenshots"
output_dir.mkdir(parents=True, exist_ok=True)

#general churn analysis
print("\nchurn distibution")
print(df["Churn"].value_counts())
print("\nChurn percentages:")
print ((df["Churn"].value_counts(normalize=True) * 100).round(2))
churn_rate = (df["Churn"] == "Yes").mean() * 100
print("\nOverall churn rate:", round(churn_rate, 2), "%")

sns.set_theme(style="whitegrid")
#chart 1:churn distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.savefig(output_dir / "01_churn_distribution.png")
plt.show()
#chart2:churn by contract
# Calculate the percentage of customers who left
df["churn_flag"] = (df["Churn"] == "Yes").astype(int)
contract_churn = (df.groupby("Contract")["churn_flag"].mean() * 100)
print("\nchurn rate by contract")
print(contract_churn.round(2))
plt.figure(figsize=(8, 5))
sns.barplot(x=contract_churn.index,y=contract_churn.values)
plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.savefig(output_dir / "02_churn_by_contract.png")
plt.show()
#chart3: tenure and churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df,x="Churn",y="tenure")
plt.title("Customer Tenure by Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")
plt.savefig(output_dir / "03_tenure_by_churn.png")
plt.show()
# chart4: monthly charges and churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df,x="Churn",y="MonthlyCharges")
plt.title("Monthly Charges by Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.savefig(output_dir / "04_monthly_charges_by_churn.png")
plt.show()
#chart5: churn by internet services
df["churn_flag"] = (df["Churn"] == "Yes").astype(int)
internet_churn = (df.groupby("InternetService")["churn_flag"].mean() * 100)
print("\nchurn rate by internet service")
print(internet_churn.round(2))
plt.figure(figsize=(8, 5))
sns.barplot(x=internet_churn.index,y=internet_churn.values)
plt.title("Churn Rate by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Churn Rate (%)")
plt.savefig(output_dir / "05_churn_by_internet_service.png")
plt.show()
#final summary
print("\nEDA COMPLETED:")
print("Total customers:", len(df))
print("Customers who left:", (df["Churn"] == "Yes").sum())
print("Customers who stayed:", (df["Churn"] == "No").sum())
print("Overall churn rate:", round(churn_rate, 2), "%")
print("\nCharts saved in:", output_dir)