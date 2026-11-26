import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

#prepare paths
base_dir = Path(__file__).resolve().parents[1]
processed_dir = base_dir / "data" / "processed"
models_dir = base_dir / "models"
models_dir.mkdir(parents=True, exist_ok=True)
#load training and testing data
x_train = pd.read_csv(processed_dir / "x_train.csv")
x_test = pd.read_csv(processed_dir / "x_test.csv")

y_train = pd.read_csv(processed_dir / "y_train.csv").squeeze()
y_test = pd.read_csv(processed_dir / "y_test.csv").squeeze()

print("Training features:", x_train.shape)
print("Testing features:", x_test.shape)
print("\nTraining target distribution:")
print(y_train.value_counts())
#logistic regression model
logistic_model = LogisticRegression(max_iter=1000, random_state=42)
logistic_model.fit(x_train, y_train)
logistic_predictions = logistic_model.predict(x_test)
#save logistic regression model
joblib.dump(logistic_model, models_dir / "logistic_model.pkl")
print("\nLogistic Regression model saved successfully!")
#decision tree model
decision_tree_model = DecisionTreeClassifier(random_state=42)
decision_tree_model.fit(x_train, y_train)
decision_tree_predictions = decision_tree_model.predict(x_test)
#save decision tree model
joblib.dump(decision_tree_model, models_dir / "decision_tree_model.pkl")
print("\nDecision Tree model saved successfully!")
#display results
results=pd.DataFrame({"Actual":y_test[:5],"LogisticRegression":logistic_predictions[:5],"DecisionTree":decision_tree_predictions[:5]})
print("\nResults:")
print(results)
#save results
results.to_csv(processed_dir / "model_predictions.csv", index=False)
print("\nModel predictions saved successfully!")