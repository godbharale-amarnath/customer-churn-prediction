# Customer Churn Prediction

Machine learning project that predicts which telecom customers are likely to churn.

## Results
- Dataset: 8,000 customers, 27 columns, churn rate 18% (synthetic teaching data)
- Best model: **Logistic Regression**, ROC-AUC 0.856 on the test set
- With tuned threshold 0.62: Accuracy 0.84, Precision 0.55, Recall 0.65, F1 0.59
- Top risk factors: ContractType, SatisfactionScore, ComplaintRaised, SupportCallsLast90Days, TenureMonths
- Targeting the top 20% riskiest customers captures 62% of churners

## Project structure
```
data/        raw CSV, cleaned CSV, train/test split
notebooks/   01 Cleaning, 02 EDA + statistics, 03 Features + preprocessing, 04 Modelling
images/      charts used in the report
reports/     report (docx), slides (pptx), cleaning log, model tables
Day_36_Problem_Definition/   problem statement, objectives, ML problem definition
```

## How to run
```
pip install pandas numpy matplotlib seaborn scikit-learn scipy jupyter
cd notebooks
jupyter notebook   # run 01 -> 02 -> 03 -> 04 in order
```

## Workflow
Problem definition -> data understanding -> cleaning -> EDA -> statistical tests -> feature engineering -> preprocessing in a Pipeline -> stratified 80/20 split -> baseline + 4 models -> evaluation (Precision, Recall, F1, ROC-AUC) -> tuning -> interpretation -> recommendations.

## Notes
Imputation, scaling and encoding are fit on training data only, inside a Pipeline, to avoid leakage. The data is synthetic, so conclusions are about association, not causation.

## Author
Amarnath Godbharale
