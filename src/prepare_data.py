import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
#prepare input file and load the cleaned dataset
base_dir = Path(__file__).resolve().parents[1]
input_file = base_dir / "data" / "processed" / "telco_churn_clean.csv"
df = pd.read_csv(input_file)
print("Dataset loaded:", df.shape)
#seperate features and target(x=featres,y=targert to predict)
x=df.drop(columns=["Churn","customerID"])
y=df["Churn"].map({"No":0,"Yes":1})
print("\nFeatures shape:", x.shape)
print("Target shape:", y.shape)
print("\nTarget distribution:")
print(y.value_counts())
#identify numerical and catogorical columns
numerical_columns = x.select_dtypes(include="number").columns.tolist()
categorical_columns = x.select_dtypes(exclude="number").columns.tolist()
print("\nNumerical columns:")
print(numerical_columns)
print("\nCategorical columns:")
print(categorical_columns)
#split data into training and testing
x_train,x_test,y_train,y_test= train_test_split(x,y,test_size=0.20,random_state=42,stratify=y)
print("\nTraining data:", x_train.shape)
print("Testing data:", x_test.shape)
#create the encoder
encoder=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
#create preprocessing
preprocessor=ColumnTransformer(transformers=[("num",StandardScaler(),numerical_columns),("cat",encoder,categorical_columns)])
#fit and transform training data
x_train_processed=preprocessor.fit_transform(x_train)
#transform testing data using training parameters
x_test_processed=preprocessor.transform(x_test)
#get new feature names:with fit_transform:numpy array,with get_feature_names_out: new string names 
feature_names=preprocessor.get_feature_names_out()
x_train_processed=pd.DataFrame(x_train_processed,columns=feature_names,index=x_train.index)
x_test_processed=pd.DataFrame(x_test_processed,columns=feature_names,index=x_test.index)
#save prepared data
processed_dir=base_dir / "data" / "processed"
models_dir=base_dir / "models"
processed_dir.mkdir(parents=True, exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)
x_train_processed.to_csv(processed_dir / "x_train.csv",index=False)
x_test_processed.to_csv(processed_dir / "x_test.csv",index=False)
y_train.to_csv(processed_dir / "y_train.csv",index=False)
y_test.to_csv(processed_dir / "y_test.csv",index=False)

print("Training examples:", len(x_train_processed))
print("Testing examples:", len(x_test_processed))
print("Number of final features:", len(feature_names))

print("\nMissing values in X_train:")
print(x_train.isnull().sum()[x_train.isnull().sum() > 0])
print("\nMissing values in X_test:")
print(x_test.isnull().sum()[x_test.isnull().sum() > 0])

print("\nTotal NaN in X_train:", x_train.isnull().sum().sum())
print("Total NaN in X_test:", x_test.isnull().sum().sum())
print("\nPrepared files saved successfully!")
