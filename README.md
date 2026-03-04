# Customer Churn Prediction

A machine learning project that predicts which customers are likely to cancel a subscription service using the Telco Customer Churn dataset. Three classification models were built and compared — Logistic Regression, Random Forest, and XGBoost — along with an interactive dashboard to visualize churn risk by customer segment.

---

## What is Customer Churn?

Churn is when a customer stops using a service. For subscription businesses, losing customers directly impacts revenue. Being able to predict *which* customers are likely to leave gives the business a chance to step in early — offer a discount, improve service, or reach out — before it's too late.

This project builds a model that takes customer data (contract type, tenure, monthly charges, etc.) and outputs a churn probability for each customer.

---

## Dataset

**Source:** [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

- 7,043 customers
- 21 features (demographics, account info, services subscribed)
- Target variable: `Churn` (Yes / No)
- Class split: ~73% stayed, ~27% churned

---

## Project Structure

```
customer-churn-prediction/
│
├── churn_prediction.ipynb      # main notebook (run this)
├── churn_model.pkl             # saved XGBoost model
├── scaler.pkl                  # saved StandardScaler
├── requirements.txt            # dependencies
└── README.md
```

---

## How to Run

**Option 1 — Google Colab (recommended)**

1. Open `churn_prediction.ipynb` in [Google Colab](https://colab.research.google.com/)
2. Run all cells from top to bottom
3. Dataset loads automatically via a direct URL — no Kaggle account needed

**Option 2 — Local**

```bash
pip install -r requirements.txt
jupyter notebook churn_prediction.ipynb
```

---

## Project Walkthrough

### 1. Exploratory Data Analysis
Before building anything, the data was explored to understand patterns. Key findings:
- Customers on **month-to-month contracts** churn at a significantly higher rate than those on 1 or 2-year contracts
- Customers with **higher monthly charges** are more likely to churn
- **New customers** (low tenure) churn more than long-term ones

### 2. Data Preprocessing
- `TotalCharges` was stored as a string — converted to numeric and filled 11 missing values with the median
- Binary columns (Yes/No) were label encoded to 0/1
- Multi-category columns were one-hot encoded
- `customerID` was dropped as it carries no predictive value

### 3. Handling Class Imbalance
With only 27% of customers being churners, a model could score 73% accuracy by just predicting "no churn" every time. To fix this, **SMOTE** (Synthetic Minority Oversampling Technique) was applied to the training data to balance the classes before model training.

### 4. Model Training
Three models were trained and evaluated:
- **Logistic Regression** — simple, interpretable baseline
- **Random Forest** — ensemble of decision trees
- **XGBoost** — gradient boosted trees, generally the strongest on tabular data

### 5. Evaluation
Since the goal is to *catch churners before they leave*, **Recall** on the churn class was prioritized over raw accuracy. Missing a churner is more costly than a false alarm.

### 6. Feature Importance
XGBoost's feature importance was used to identify the top drivers of churn — contract type, tenure, and monthly charges consistently ranked highest.

### 7. Dashboard
An interactive Plotly dashboard was built showing churn risk distribution, risk by contract type, monthly charges vs churn probability, and average churn risk by tenure group.

---

## Results

| Model | Accuracy | ROC-AUC | Churn Recall |
|---|---|---|---|
| Logistic Regression | 74% | 0.84 | **0.80** |
| Random Forest | 78% | 0.83 | 0.59 |
| XGBoost | 78% | 0.84 | 0.65 |

### Key Takeaways

- **Logistic Regression** had the best recall on churners (0.80), meaning it correctly identified 80% of customers who actually left. For a business that wants to minimize missed churners, this is the most useful model.
- **XGBoost and Random Forest** were more balanced — better at avoiding false alarms but missed more actual churners.
- All three models achieved a **ROC-AUC of 0.83–0.84**, meaning they're all reasonably good at ranking high-risk customers above low-risk ones.
- The main trade-off across all models is precision vs recall on the churn class — flagging more churners means also flagging some customers who were going to stay.

### Top Churn Drivers (from XGBoost Feature Importance)
1. Contract type (month-to-month customers churn most)
2. Tenure (newer customers are higher risk)
3. Monthly charges (higher bills = higher churn probability)
4. Internet service type
5. Paperless billing

---

## Dependencies

```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
xgboost
plotly
joblib
```

Install with:
```bash
pip install -r requirements.txt
```

---

## References

- Dataset: [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- SMOTE: [imbalanced-learn documentation](https://imbalanced-learn.org/stable/)
- XGBoost: [xgboost documentation](https://xgboost.readthedocs.io/)
