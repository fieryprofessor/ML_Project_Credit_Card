# Credit Card Fraud Detection Using Machine Learning

## 1. Abstract
This project develops a machine learning-based fraud detection system that classifies credit card transactions as fraudulent or legitimate. The system uses five required models: Random Forest, XGBoost, Isolation Forest, Autoencoder, and Logistic Regression. The objective is to support real-time fraud analysis with high detection performance and clear model analytics through a Flask backend and React dashboard.

---

## 2. Table of Contents
1. Abstract  
2. Table of Contents  
3. Introduction  
4. Problem Statement  
5. Objectives  
6. Literature Review  
7. Methodology  
8. System Architecture  
9. Implementation  
10. Results  
11. Discussion  
12. Applications  
13. Future Scope  
14. Conclusion  
15. References  
16. Appendix  

---

## 3. Introduction
- **Overview of machine learning in fraud detection:** Machine learning can detect hidden transaction patterns and anomalies faster than manual rule systems.
- **Importance of fraud prediction:** Financial fraud causes major monetary losses, customer distrust, and compliance risks.
- **Motivation for the project:** Traditional static rules often fail against evolving fraud behavior, so adaptive model-driven detection is needed.

---

## 4. Problem Statement
Credit card fraud is difficult to identify manually due to high transaction volumes and complex attack patterns. This project builds a predictive system that analyzes transaction features and flags likely fraudulent transactions in near real time.

---

## 5. Objectives
- Build a binary classification and anomaly detection pipeline for fraud detection
- Compare performance across five required models
- Improve fraud detection quality using both supervised and unsupervised methods
- Provide a user-friendly web dashboard for analytics and prediction

---

## 6. Literature Review
- **Existing fraud detection systems:** Most use rule engines and supervised classifiers trained on historic transactions.
- **ML techniques used in finance:** Ensemble models (Random Forest, boosting), linear models (Logistic Regression), and anomaly detectors (Isolation Forest, Autoencoders).
- **Limitations of existing approaches:** Class imbalance, concept drift, and reduced interpretability for deep/non-linear models.

---

## 7. Methodology

### 7.1 Data Collection
- Dataset used: **European Card Fraud Dataset** (`creditcard_2023.csv`)
- Features include anonymized PCA components (`V1` to `V28`) and `Amount`
- Target label: `Class` (0 = legitimate, 1 = fraud)

### 7.2 Data Preprocessing
- Loaded dataset with Pandas
- Selected model input features: `V1...V28` and `Amount`
- Performed train-test split with stratification
- Applied scaling where needed (Logistic Regression, Isolation Forest, Autoencoder)

### 7.3 Model Development
Algorithms used (as required):
- Random Forest
- XGBoost
- Isolation Forest
- Autoencoder (implemented with `MLPRegressor` reconstruction)
- Logistic Regression

### 7.4 Model Evaluation
Metrics used:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC (where score/probability is available)
- Confusion Matrix

---

## 8. System Architecture
- **Input:** Transaction feature vector (`V1...V28`, `Amount`)
- **Processing:** User-selected trained ML model via Flask inference API
- **Output:** Fraud/Legitimate prediction, model-specific score, and dashboard analytics

### Block Diagram (Textual)
`Transaction Data -> Preprocessing -> Selected Model -> API Response -> React Dashboard`

---

## 9. Implementation
### Tools and Technologies
- Python
- Flask, NumPy, Pandas, Scikit-learn, XGBoost, Joblib
- React.js, Chart.js, Axios, Vite

### Steps
1. Data loading from CSV
2. Preprocessing and train-test split
3. Training all five required models
4. Saving models with Joblib (`backend/models/`)
5. Exposing analytics and prediction APIs in Flask (including sample legit/fraud input records)
6. Displaying metrics/charts and prediction UI in React with dedicated pages:
   - Home
   - Charts
   - Real-Time Prediction
7. Enabling model-wise prediction with frontend model selector
8. Adding one-click sample autofill buttons for fraud and legitimate test cases
9. Adding confusion matrix visualization for selected model in Charts page

---

## 10. Results
- Model metrics are generated and stored in `backend/artifacts/metrics.json`
- Dashboard compares all required models visually (bar chart + detailed metrics table)
- Confusion matrix is available and visualized model-wise for interpretability
- Class distribution is displayed with a compact pie chart
- API returns prediction output for the user-selected model
- Frontend provides clean probability/score display (formatted cards, not raw JSON blocks)

---

## 11. Discussion
- **Strengths:**
  - Combines supervised and unsupervised approaches
  - Supports explainable comparison through charts and tabular metrics
  - Real-time usable via API and interactive frontend with model selector
  - Dataset-based sample autofill improves demo usability
- **Limitations:**
  - Performance depends on dataset characteristics
  - Threshold-based anomaly models may need retuning on new data
  - Real production usage requires monitoring for data drift

---

## 12. Applications
- Banking fraud monitoring systems
- Card payment risk scoring pipelines
- Fraud analytics dashboards for operations teams

---

## 13. Future Scope
- Deploy with streaming transaction pipelines for real-time scoring
- Add drift detection and periodic retraining workflows
- Improve explainability with SHAP/LIME integration
- Add authentication and role-based access to dashboard

---

## 14. Conclusion
The project demonstrates a practical, end-to-end fraud detection system using machine learning. By combining Random Forest, XGBoost, Isolation Forest, Autoencoder, and Logistic Regression, it provides reliable fraud identification, model analytics, and real-time prediction support through a Flask + React architecture.

---

## 15. References
- [Kaggle - Credit Card Fraud Detection Datasets](https://www.kaggle.com/)
- Scikit-learn Documentation
- XGBoost Documentation
- Research articles on financial fraud detection using machine learning

---

## 16. Appendix
- **Code files:** `backend/train_models.py`, `backend/app.py`, `frontend/src/App.jsx`
- **Saved models:** `backend/models/*.joblib`
- **Dataset sample columns:** `V1...V28`, `Amount`, `Class`
- **UI components:** `frontend/src/components/ModelMetricsChart.jsx`, `frontend/src/components/ModelMetricsTable.jsx`, `frontend/src/components/ConfusionMatrixCard.jsx`, `frontend/src/components/ClassDistributionChart.jsx`
