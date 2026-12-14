# Customer Churn Prediction
 
## Project Overview
 
A supervised classification project that identifies telecom customers at risk of leaving, using a dataset of 7,043 customers.
 
## Technologies
 
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn
 
## Workflow
 
1. Explore and clean the customer data.
2. Analyze churn patterns.
3. Split into training (80%) and test (20%) sets, stratified by churn.
4. Scale numerical features and one-hot encode categorical features.
5. Train Logistic Regression and Decision Tree models.
6. Evaluate and compare both models.
 
## Results
 
### Churn patterns
 
- Overall churn rate: **26.5%**
- By contract: month-to-month **42.7%**, one year **11.3%**, two year **2.8%**
- By internet service: fiber optic **41.9%**, DSL **19.0%**, no internet **7.4%**
 
### Model performance (1,409 test customers)
 
| Model | Accuracy | Precision | Recall | F1 score |
|---|---|---|---|---|
| Logistic Regression | 80.6% | 65.7% | 55.9% | 60.4% |
| Decision Tree | 72.1% | 47.5% | 49.2% | 48.4% |
 
Logistic Regression performed better on all four metrics. It still misses about 44% of customers who churn, so improving recall is the next step. For reference, always predicting "no churn" would give about 73.5% accuracy.
 
![Model comparison](screenshots/model_comparison.png)
 
![Logistic Regression confusion matrix](screenshots/logistic_regression_confusion_matrix.png)
 
## Installation
 
```bash
git clone https://github.com/DevHoussem/customer_churn_prediction.git
cd customer_churn_prediction
pip install -r requirements.txt
```
 
Place `Customer-Churn.csv` in `data/raw/`, then run:
 
```bash
python src/explore_data.py
python src/clean_data.py
python src/analyse_data.py
python src/prepare_data.py
python src/train_model.py
python src/evaluate.py
```
 
## Author
 
Houssem Rabhi
