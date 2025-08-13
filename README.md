# ​ Student Depression Risk Prediction

An end-to-end machine learning project that predicts the risk of depression among students based on academic, lifestyle, and demographic factors. Includes **data cleaning, model comparison, and a deployed Streamlit web application** where users can fill out a survey and instantly receive depression risk predictions.

---

##  Dataset

- **Student Depression Dataset**, sourced from Kaggle: [Student Depression Dataset by hopesb](https://www.kaggle.com/datasets/hopesb/student-depression-dataset/data)

---

##  Project Overview

This project covers:

- **Data Preprocessing** – handling missing values, encoding categorical data (one-hot for City), feature engineering, and filtering out low-frequency categories.
- **Exploratory Data Analysis** – correlation heatmaps and visual exploration of factors contributing to depression risk.
- **Model Training & Evaluation** – training nine different machine learning models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM, KNN, Naïve Bayes, XGBoost, LightGBM), comparing their performance, and selecting the best model.
- **Model Export** – saving the best model along with its `StandardScaler` and `OneHotEncoder` (for City) via **Joblib**.
- **Deployment** – building an interactive **Streamlit web app** for real-time depression risk prediction, with full preprocessing workflow replicated.

---

##  Tech Stack

- **Python**  
- **Libraries:** Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, Seaborn, Matplotlib  
- **Deployment:** Streamlit  
- **Serialization:** Joblib  

---

##  Key Features

- **Smart Preprocessing:** Filters rare categories, encodes City via one-hot encoding, generates new features (e.g., sleep duration categories, degree level).
- **Model Suite:** Implements and evaluates nine classifiers to find the most effective predictor.
- **Insightful Evaluation:** Uses accuracy scores, confusion matrices, and visual comparisons to choose the best model.
- **Seamless Deployment:** Integrates model, scaler, and encoder into a Streamlit app with input mapping and prediction display.
- **Confidence Scores:** App shows both prediction and associated probability to reflect model confidence.

---


### 1. Clone the Repository
```bash
git clone https://github.com/vs-devan/Student-Depression.git
cd Student-Depression