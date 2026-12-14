# Customer Churn Prediction

## Project Overview

Customer churn prediction is a supervised model that helps businesses identify at-risk customers so they can take proactive retention actions. This project uses historical customer data to train a classification model that estimates churn probability.

## Technologies
- Python
- Pandas
- Numpy
- Matplotlib
- Seaborn
- scikit-learn

## Workflow

1. Load the customer dataset.
2. Clean the data and engineer useful features.
3. Split the data into training and testing sets.
4. Train one or more classification models.
5. Evaluate model performance.
6. Use the best model to predict customer churn.

## Installation

### 1. Clone the repository:
```bash
git clone https://github.com/DevHoussem/customer-churn-prediction.git
cd sales-data-analysis
```
### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. ADD the dataset

Place `Customer-Churn.csv` in `data/raw/`.

### 4. Run the project

```bash
python src/explore_data.py
python src/clean_data.py
python src/analyze_data.py
python src/prepare_data.py
python src/train_data.py
python src/evaluate.py
```

## Author

Houssem Rabhi
