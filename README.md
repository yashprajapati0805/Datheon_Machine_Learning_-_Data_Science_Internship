# Datheon Machine Learning & Data Science Internship

Three end-to-end machine learning projects built for the Datheon internship: a multi-class classifier, a regression model with regularization, and a customer churn classifier that handles class imbalance.

## Projects at a glance

| Task | Problem | Models | Key result |
|---|---|---|---|
| [Task 1](Task-1) | Iris species classification | Logistic Regression, Decision Tree | 100% accuracy on the held-out test split |
| [Task 2](Task-2) | California house price prediction | Ridge, Lasso (GridSearchCV), OLS baseline | R² ≈ 0.61, RMSE ≈ 71,000 |
| [Task 3](Task-3) | Telecom customer churn prediction | Random Forest, XGBoost (SMOTE) | ROC-AUC 0.788 (RF) and 0.797 (XGBoost) |

---

## Task 1: Multi-Class Classification (Iris)

**Goal:** classify iris flowers into setosa, versicolor and virginica from four measurements.

**Approach**
- Standardized the four features with `StandardScaler` and checked feature correlations with a heatmap.
- Stratified 80/20 train/test split.
- Trained **Logistic Regression** and a **Decision Tree**, and compared accuracy, precision, recall and F1 (weighted).
- Plotted decision regions (sepal length vs. petal length) with `mlxtend`.
- Built a scaler + model pipeline with an interactive cell that predicts the species from measurements you type in.

**Result:** both models scored 100% on accuracy, precision, recall and F1. The test split is only 30 flowers and Iris is an easy dataset, so this shows the pipeline works but is not a hard benchmark.

📁 `Task-1/main.ipynb`, `Task-1/iris.csv`

---

## Task 2: Regression with Regularization (California Housing)

**Goal:** predict `median_house_value` for California districts (20,640 rows).

**Approach**
- Filled the 207 missing `total_bedrooms` values with the column mean.
- Label-encoded `ocean_proximity` and standardized all nine features.
- Tuned **Ridge** and **Lasso** with `GridSearchCV` (alpha in 0.01, 0.1, 1, 10, 100; 5-fold CV; scored on RMSE, MAE and R²).
- Compared both against an **OLS** baseline using prediction-vs-actual plots and residual distributions.

**Results (80/20 split, test set)**

| Model | Best alpha | RMSE | MAE | R² |
|---|---|---|---|---|
| Ridge | 10 | 71,064 | 51,827 | 0.615 |
| Lasso | 10 | 71,092 | 51,844 | 0.614 |
| OLS (baseline) | n/a | 71,099 | 51,847 | 0.614 |

**Takeaway:** regularization barely changes the score, so the limit here comes from the linear model itself, not from overfitting. Tree-based models or feature engineering (for example rooms per household, or a one-hot encoding of `ocean_proximity`) would be the next step.

📁 `Task-2/task2.ipynb`, `Task-2/house.csv`

---

## Task 3: Customer Churn Classifier (Random Forest & XGBoost)

**Goal:** predict which telecom customers will churn, on the Telco Customer Churn dataset (7,043 customers, about 26.5% churn).

**Approach**
- Converted `TotalCharges` to numeric with `errors="coerce"`.
- One-hot encoded the categorical features.
- Balanced the training data with **SMOTE** (`imbalanced-learn`).
- Trained **Random Forest** and **XGBoost** classifiers, with 5-fold stratified cross-validation.
- Evaluated both on the held-out test set with ROC curves and ROC-AUC.
- Extracted the top-10 most influential features from each model.

**Results (test set)**

| Model | ROC-AUC |
|---|---|
| Random Forest | 0.788 |
| XGBoost | 0.797 |

**Key finding:** contract type is the strongest driver of churn in both models. Month-to-month customers are far more likely to leave than two-year customers. Missing online security or tech support, and fiber-optic internet, also rank high.

📁 `Task-3/task-3.ipynb`, `Task-3/Telco_customer_churn.csv`

---

## Repository structure

```
.
├── Task-1/
│   ├── main.ipynb
│   └── iris.csv
├── Task-2/
│   ├── task2.ipynb
│   └── house.csv
├── Task-3/
│   ├── task-3.ipynb
│   └── Telco_customer_churn.csv
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/yashprajapati0805/Datheon_Machine_Learning_-_Data_Science_Internship.git
cd Datheon_Machine_Learning_-_Data_Science_Internship
pip install -r requirements.txt
jupyter lab
```

Open a notebook inside its own task folder and run all cells. Each notebook reads its CSV from the same folder. The last cells of the Task 1 notebook use `input()` to ask for flower measurements.

## Tech stack

Python · pandas · NumPy · scikit-learn · imbalanced-learn · XGBoost · mlxtend · Matplotlib · Seaborn · Jupyter

## Author

[@yashprajapati0805](https://github.com/yashprajapati0805)
