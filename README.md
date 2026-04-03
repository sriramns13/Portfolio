# Portfolio
# Data Science & Machine Learning Portfolio

Hi, I am N. S. Sriram, a data science and machine learning enthusiast with a strong focus on applied statistics, model building, and end‑to‑end problem solving.  
This repository is a central hub that links to my key projects and briefly explains what each one demonstrates.

---

## Projects

### 1. Hotel Booking Cancellation Prediction
**Repository:** [hotel-booking-cancellation](https://github.com/sriramns13/hotel-booking-cancellation)

- Built an end‑to‑end ML pipeline to predict hotel booking cancellations for INN Hotels Group (Portugal).  
- Performed extensive EDA, handled duplicate and anomalous records, and engineered features such as lead time and special requests.  
- Compared logistic regression with a decision tree model; selected a post‑pruned decision tree achieving an F1 score of around 0.90 on the test set, with balanced precision and recall.

### 2. EasyVisa: US Visa Approval Prediction
**Repository:** [easyvisa-visa-approval](https://github.com/sriramns13/easyvisa-visa-approval)

- Built tree‑based models (Decision Tree, Random Forest, Bagging, AdaBoost, XGBoost) to predict US employment‑based visa certification vs denial.
- Handled class imbalance with SMOTE and random undersampling; tuned XGBoost via GridSearchCV to reach ~0.80 F1 on the test set.
- Derived business insights on how education, full‑time employment, training requirements, continent, and wage structure influence visa approval likelihood.

### 3. Online Retail Customer Churn Prediction
**Repository:**[Online-Retail-Customer-Churn-Prediction](https://github.com/sriramns13/Online-Retail-Customer-Churn-Prediction)

- Performed EDA on 1,000 online retail customers to understand demographics, spending behaviour, satisfaction, engagement and churn patterns.
- Built Decision Tree, XGBoost and AdaBoost models and selected a tuned AdaBoost classifier focused on high Recall to correctly identify most churners.
- Used feature importances to show how transaction amount, recency, income and tenure relate to churn and translated results into concrete retention strategies (discounts, loyalty benefits, re‑engagement campaigns).

### 4. Online Payment Fraud Detection
**Repository:** [Online-Payment-Fraud-Detection](https://github.com/sriramns13/Online-Payment-Fraud-Detection)

- Built an end‑to‑end fraud detection pipeline on the PaySim synthetic transactions dataset with 6.3M+ records, focusing on high‑recall detection of fraudulent online payments for a bank.
- Performed EDA to uncover that fraud occurs only in `TRANSFER` and `CASH_OUT` transactions, with just 0.13% of all transactions labeled as fraud, and showed the bank’s rule‑based system (`isFlaggedFraud`) catches only 16 of 8,213 fraud cases.
- Engineered balance‑based features (sender/receiver balance differences and errors, transaction‑type flags) to capture anomalies in how funds move between accounts.
- Trained Logistic Regression and XGBoost models, then tuned a GPU‑accelerated XGBoost classifier with class‑imbalance handling (`scale_pos_weight = 767`), achieving around 0.99 recall, 0.98 precision, 0.99 F1, and 1.00 accuracy on the test set.
- Optimised the pipeline for large‑scale data in Google Colab using native XGBoost GPU CV, Parquet data caching, and model checkpointing to significantly reduce RAM usage and retraining time.
- Converted model outputs into concrete business recommendations: strict monitoring of `TRANSFER`/`CASH_OUT`, real‑time screening before processing, manual review of large balance anomalies, feedback loops, and threshold tuning based on fraud cost trade‑offs.

---

## Skills Highlighted

- Supervised learning: logistic regression,linear Regression, decision trees,Ensemble techniques, model evaluation (precision, recall, F1, confusion matrix, RMSE, R Squared).  
- Data preparation: handling duplicates, imputing invalid values, encoding categorical variables, train/test splits.  
- Analysis & communication: exploratory data analysis, visualization, and translating model insights into business recommendations.

---

## Contact

- GitHub: [github.com/sriramns13](https://github.com/sriramns13)  
- Email: [sriramns13@gmail.com](mailto:sriramns13@gmail.com)
