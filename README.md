# 💳 Credit Card Fraud Detection using Machine Learning

## 📌 Project Overview

This project builds a Machine Learning model to detect fraudulent credit
card transactions. It uses Logistic Regression and is deployed using
Streamlit to allow real-time predictions through a web interface.

------------------------------------------------------------------------

## 🚀 Features

-   Handles imbalanced dataset using undersampling
-   Logistic Regression classification model
-   Model performance evaluation (Training & Testing Accuracy)
-   Streamlit-based interactive web app
-   Real-time fraud prediction

------------------------------------------------------------------------

## 📊 Dataset

The dataset used is the **Credit Card Fraud Detection dataset**. It
contains anonymized features (V1--V28), Time, Amount, and a target
variable:

-   `0` → Legitimate Transaction\
-   `1` → Fraudulent Transaction

For performance optimization, only the first 100,000 rows were used in
this implementation.

------------------------------------------------------------------------

## 🧠 Machine Learning Workflow

1.  Data Loading
2.  Handling Class Imbalance (Undersampling)
3.  Train-Test Split
4.  Model Training (Logistic Regression)
5.  Model Evaluation
6.  Deployment using Streamlit

------------------------------------------------------------------------

## 🛠️ Technologies Used

-   Python
-   NumPy
-   Pandas
-   Scikit-learn
-   Streamlit

------------------------------------------------------------------------

## ⚙️ Installation

Clone the repository:

``` bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

Run the Streamlit app:

``` bash
streamlit run app.py
```

------------------------------------------------------------------------

## 📈 Model Performance

-   Training Accuracy: 1.0000
-   Testing Accuracy: 0.9000

Note: Due to undersampling and dataset size reduction, slight
overfitting may occur.

------------------------------------------------------------------------

## 🔎 How to Use

1.  Run the Streamlit app.
2.  Enter transaction feature values separated by commas.
3.  Click **Predict**.
4.  The app will display whether the transaction is Legitimate or
    Fraudulent.

------------------------------------------------------------------------

## 📌 Future Improvements

-   Use SMOTE instead of undersampling
-   Add Precision, Recall, F1-score metrics
-   Add ROC Curve visualization
-   Deploy using FastAPI for production use
-   Save trained model using joblib

------------------------------------------------------------------------

## 👨‍💻 Author

Hardik Gupta\
B.Tech (Electronics Engineering - VLSI Design & Technology)\
AI/ML & Finance Enthusiast

------------------------------------------------------------------------

⭐ If you found this project useful, consider giving it a star!
