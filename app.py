import os
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Page configuration
st.set_page_config(
    page_title="NextGen Loan AI Approval System",
    page_icon="🏦",
    layout="centered"
)

# Robust path handling
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(BASE_DIR, "loan_approval_dataset.csv")
if not os.path.exists(dataset_path):
    dataset_path = "loan_approval_dataset.csv"

# Cache model so it does not retrain on every input change
@st.cache_resource
def load_and_train_model(csv_path: str):
    df = pd.read_csv(csv_path)

    # Clean column names
    df.columns = df.columns.str.strip()

    # Convert loan status
    df["loan_status"] = (
        df["loan_status"]
        .astype(str)
        .str.strip()
        .map({"Approved": 1, "Rejected": 0})
    )

    # Select features
    features = [
        "no_of_dependents",
        "education",
        "self_employed",
        "income_annum",
        "loan_amount",
        "loan_term",
        "cibil_score",
        "residential_assets_value",
        "commercial_assets_value",
        "luxury_assets_value",
        "bank_asset_value"
    ]

    X = df[features].copy()
    y = df["loan_status"]

    # Convert Yes/No and Graduate/Not Graduate
    X["education"] = X["education"].astype(str).str.strip().map({
        "Graduate": 1,
        "Not Graduate": 0
    })

    X["self_employed"] = X["self_employed"].astype(str).str.strip().map({
        "Yes": 1,
        "No": 0
    })

    X = X.fillna(0)

    # Train model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model

model = load_and_train_model(dataset_path)

# Frontend UI
st.title("🏦 NEXTGEN LOAN AI APPROVAL SYSTEM")
st.write("Enter customer details to predict loan approval.")

col1, col2 = st.columns(2)

with col1:
    no_of_dependents = st.number_input("No. of Dependents", min_value=0, max_value=10, value=2)
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    income_annum = st.number_input(
        "Annual Income (₹)",
        min_value=100000,
        max_value=100000000,
        value=2500000,
        step=50000
    )
    loan_amount = st.number_input(
        "Loan Amount (₹)",
        min_value=100000,
        max_value=100000000,
        value=5000000,
        step=50000
    )
    loan_term = st.number_input("Loan Term (Years)", min_value=1, max_value=30, value=10)

with col2:
    cibil_score = st.number_input("CIBIL Score (300 - 900)", min_value=300, max_value=900, value=750)
    residential_assets_value = st.number_input(
        "Residential Assets Value (₹)",
        min_value=0,
        value=10000000,
        step=100000
    )
    commercial_assets_value = st.number_input(
        "Commercial Assets Value (₹)",
        min_value=0,
        value=5000000,
        step=100000
    )
    luxury_assets_value = st.number_input(
        "Luxury Assets Value (₹)",
        min_value=0,
        value=200000,
        step=50000
    )
    bank_asset_value = st.number_input(
        "Bank Asset Value (₹)",
        min_value=0,
        value=5000000,
        step=100000
    )

if st.button("Predict Loan Status", type="primary", use_container_width=True):
    new_data = pd.DataFrame([{
        "no_of_dependents": no_of_dependents,
        "education": 1 if education == "Graduate" else 0,
        "self_employed": 1 if self_employed == "Yes" else 0,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value
    }])

    prediction = model.predict(new_data)[0]
    prob = model.predict_proba(new_data)[0][1]

    st.markdown("---")
    if prediction == 1:
        st.success(f"✅ **Loan Status: APPROVED** (Approval Confidence: {prob * 100:.1f}%)")
    else:
        st.error(f"❌ **Loan Status: REJECTED** (Approval Confidence: {prob * 100:.1f}%)")
