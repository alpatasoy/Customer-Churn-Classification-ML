# Bank Customer Churn Classification

An end-to-end machine learning pipeline for predicting bank customer churn using scikit-learn.

## Problem Statement

Given a dataset of 10,000 bank customers, the goal is to predict whether a customer will exit (churn) based on their demographic and account information. The target variable is `Exited` (1 = churned, 0 = retained).

The dataset is imbalanced: ~20.6% of customers churned in the training set and ~19.5% in the test set.

## Dataset

**File:** `Project1.csv`  
**Shape:** 10,000 rows × 14 columns

| Column | Description |
|---|---|
| RowNumber | Row index (dropped) |
| CustomerId | Customer ID (dropped) |
| Surname | Customer surname (dropped) |
| CreditScore | Credit score |
| Geography | Country (France, Spain, Germany) |
| Gender | Male / Female |
| Age | Customer age |
| Tenure | Years as a customer |
| Balance | Account balance |
| NumOfProducts | Number of bank products held |
| HasCrCard | Has a credit card (0/1) |
| IsActiveMember | Is an active member (0/1) |
| EstimatedSalary | Estimated annual salary |
| **Exited** | **Target: churned (1) or retained (0)** |

**Train/Test split:** first 8,000 rows for training, remaining 2,000 for testing.

## Pipeline

Each model uses the same preprocessing pipeline:

1. **OneHotEncoding** — `Geography` encoded into binary columns
2. **Binary encoding** — `Gender` mapped to Male=0, Female=1
3. **MinMaxScaler** — applied to `CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `EstimatedSalary`
4. **SelectKBest** — feature selection using `mutual_info_classif` (k tuned via grid search)
5. **Classifier** — tuned with 5-fold Stratified K-Fold cross-validation, optimizing F1 score

## Models & Results

| Model | Best Params | CV F1 | Test Accuracy | Test Precision (churn) | Test Recall (churn) | Test F1 (churn) |
|---|---|---|---|---|---|---|
| Logistic Regression | C=215.4, k=8 | — | 0.81 | 0.65 | 0.19 | 0.29 |
| Decision Tree | max_depth=9, k=7 | 0.559 | 0.83 | 0.62 | 0.43 | 0.51 |
| Random Forest | n_estimators=300, k=8 | 0.565 | 0.84 | 0.64 | 0.47 | 0.54 |

**Selected model: Random Forest** — best overall balance of precision, recall, and F1 on the churn class, with the highest accuracy.

> **Note on metric choice:** Precision on the churned class is prioritized to avoid falsely labeling retained customers as churned (and potentially cutting services to loyal customers). Random Forest edges out Logistic Regression in recall and F1 while matching it in precision.

## Requirements

```
numpy
pandas
scikit-learn
```
