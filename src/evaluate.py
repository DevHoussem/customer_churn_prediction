import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
#pathes
base_dir = Path(__file__).resolve().parents[1]
processed_dir = base_dir / "data" / "processed"
models_dir = base_dir / "models"
reports_dir = base_dir / "reports"
screenshots_dir = base_dir / "screenshots"
reports_dir.mkdir(parents=True, exist_ok=True)
screenshots_dir.mkdir(parents=True, exist_ok=True)
#load datas
X_test = pd.read_csv(processed_dir / "x_test.csv")
y_test = pd.read_csv(processed_dir / "y_test.csv").squeeze("columns")
print("Testing features:", X_test.shape)
print("Testing target:", y_test.shape)
#load the two models
logistic_model = joblib.load(models_dir / "logistic_model.pkl")
tree_model = joblib.load(models_dir / "decision_tree_model.pkl")
#predictions
logistic_predictions = logistic_model.predict(X_test)
tree_predictions = tree_model.predict(X_test)
#calculate evaluation metrics
models = {
    "Logistic Regression": logistic_predictions,
    "Decision Tree": tree_predictions}
results = []
for model_name, predictions in models.items():
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, pos_label=1, zero_division=0)
    recall= recall_score(y_test, predictions, pos_label=1, zero_division=0)
    f1=f1_score(y_test, predictions, pos_label=1, zero_division=0)
    results.append({"Model:":model_name,
                    "accuracy":accuracy,
                    "precision:":precision,
                    "recall:":recall,
                    "f1_score:":f1,
                })
#save model comparison
results_df = pd.DataFrame(results)
print("\n model comparison")
print(results_df.round(4))
results_df.to_csv(reports_dir / "model_comparison.csv",index=False)
#clasification reports
for model_name, predictions in models.items():
    print(f"\nClassification Report: {model_name}")
    print(classification_report(y_test,predictions,target_names=["No Churn", "Churn"],zero_division=0))
#confusion metrics
for model_name, predictions in models.items():
    cm=confusion_matrix(y_test,predictions,labels=[0,1])
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=["No Churn","Churn"],yticklabels=["No Churn","Churn"])
    plt.title(f"confusion Matrix-{model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    filename = model_name.lower().replace(" ", "_")
    plt.savefig(screenshots_dir / f"{filename}_confusion_matrix.png")
    plt.close()
#compare model performances
metrics = ["accuracy", "precision", "recall", "f1-score"]
plot_df= results_df.set_index(results_df.columns[0])
ax=plot_df.plot(kind="bar",figsize=(11,6),ylim=(0,1.1))
for container in ax.containers:
    ax.bar_label(container,fmt="%.3f",padding=3,fontsize=8,rotation=90)

plt.title("Model performance Comparison")
plt.ylabel("Score")
plt.xlabel("Model")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(screenshots_dir / "model_comparison.png")
plt.close()
print("Results saved in the reports folder.")
print("Charts saved in the screenshots folder.")