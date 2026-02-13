import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import streamlit as st

# -----------------------------------
# Load data (only first 100000 rows)
# -----------------------------------
data = pd.read_csv('creditcard.csv')

# -----------------------------------
# Separate legitimate and fraudulent
# -----------------------------------
legit = data[data.Class == 0]
fraud = data[data.Class == 1]

# Undersample legitimate transactions
legit_sample = legit.sample(n=len(fraud), random_state=2)
data = pd.concat([legit_sample, fraud], axis=0)

# -----------------------------------
# Split into features and target
# -----------------------------------
X = data.drop(columns="Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=2
)

# -----------------------------------
# Train Logistic Regression model
# -----------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -----------------------------------
# Evaluate model
# -----------------------------------
train_acc = accuracy_score(model.predict(X_train), y_train)
test_acc = accuracy_score(model.predict(X_test), y_test)

# -----------------------------------
# Streamlit App
# -----------------------------------
st.title("Credit Card Fraud Detection Model")

st.write(f"Training Accuracy: {train_acc:.4f}")
st.write(f"Testing Accuracy: {test_acc:.4f}")

st.write("Enter all feature values separated by commas:")

input_df = st.text_input('Input All features')
input_df_lst = input_df.split(',')

submit = st.button("Submit")

if submit:
    try:
        features = np.array(input_df_lst, dtype=np.float64)
        prediction = model.predict(features.reshape(1, -1))

        if prediction[0] == 0:
            st.success("Legitimate transaction")
        else:
            st.error("Fraudulent transaction")

    except:
        st.error("Invalid input. Please enter numeric values separated by commas.")
