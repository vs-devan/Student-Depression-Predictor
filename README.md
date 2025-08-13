# 🎓 Student Depression Risk Prediction

An end-to-end machine learning project that predicts the risk of depression among students based on academic, lifestyle, and demographic factors.  
Includes **data cleaning, model comparison, and a deployed Streamlit web application** where users can fill out a survey and instantly receive depression risk predictions.

---

## 📌 Project Overview
This project uses a real-world **Student Depression Dataset** to:
- Perform **data preprocessing** (handling missing values, encoding categorical variables, feature engineering).
- Explore correlations between lifestyle/academic factors and depression risk.
- Train and evaluate **9 different machine learning models**.
- Select the **best-performing model** and deploy it as an interactive **Streamlit app**.

---

## ⚙️ Tech Stack
- **Programming:** Python  
- **Libraries:** Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, Seaborn, Matplotlib  
- **Deployment:** Streamlit  
- **Serialization:** Joblib  

---

## 🛠 Features
- **Data Preprocessing:**  
  - Removed low-frequency cities and outlier age groups.
  - Converted categorical features into numerical format.
  - Applied one-hot encoding to the `City` column.
  - Feature engineering for degree classification and sleep duration.
- **Model Training:**  
  - Logistic Regression  
  - Decision Tree  
  - Random Forest  
  - Gradient Boosting  
  - Support Vector Machine (SVM)  
  - K-Nearest Neighbors (KNN)  
  - Naïve Bayes  
  - XGBoost  
  - LightGBM  
- **Evaluation:**  
  - Accuracy, confusion matrices, correlation heatmaps, and comparison plots.
- **Deployment:**  
  - Saved the trained model, scaler, and encoder with Joblib.
  - Built a Streamlit app for real-time predictions.

---

## 📊 Dataset
- Source: Student Depression Dataset (Kaggle)
- Target Variable: `Depression` (0 = No Depression, 1 = Depression)
- Example features:
  - Gender, Age, Academic Pressure, CGPA, Study Satisfaction, Sleep Duration, Dietary Habits, Suicidal Thoughts, Study Hours, Financial Stress, Family History, Degree, City.

---

## 🚀 Running the Project Locally

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/vs-devan/Student-Depression.git
cd Student-Depression