# 🏦 NextGen Loan AI — Intelligent Loan Approval & Risk Assessment Platform

A full-stack, enterprise-grade loan approval web application built with **React.js**, **Flask**, a trained **Random Forest Machine Learning model (98.13% Accuracy)**, and **MongoDB** persistence with automatic fallback storage.

---

## 🌟 Key Features

1. **Secure Authentication & Session Management**:
   - User Registration (Name, Email, Mobile Number, Password) & Login with hashed passwords (`werkzeug.security`) and **JWT tokens**.
   - Automatic dashboard redirect after registration and persistent login across page refreshes.
   - Duplicate email detection (`"This email is already registered. Please sign in."`) with a direct Sign In option.

2. **Underwriting Loan Application Form**:
   - **Personal details**: Full name, age, education status, number of dependents.
   - **Employment & Income**: Select from **Salaried**, **Business**, or **Self-Employed** with specialized underwriting rules.
   - **Financials**: Annual income, auto-calculated monthly income, existing monthly EMI obligations, and loan purpose.
   - **Credit & Assets**: Interactive CIBIL/Credit score slider (300 to 900) with dynamic color tiering (Poor, Fair, Good, Excellent), residential assets, commercial assets (prioritized for business applicants), luxury assets, and liquid bank reserves.
   - **Live Pre-Submission Ratios**: Real-time calculation of prospective EMI, Debt-to-Income (DTI %), Loan-to-Income (LTI) multiplier, and Total Collateral Coverage.
   - **1-Click Test Scenarios**: One-click preset loaders for *Salaried Prime (Approval)*, *Business Expansion (Approval)*, *Subprime (Rejection)*, and *Moderate Profile*.

3. **Machine Learning Model (Random Forest)**:
   - Trained on `loan_approval_dataset.csv` (4,269 applicant records).
   - **Test Accuracy**: `98.13%`
   - **ROC-AUC Score**: `0.9986`
   - **F1-Score**: `0.9850`
   - Evaluates multi-dimensional feature importance: CIBIL score, loan term, loan principal, income, asset backing, and debt servicing.

4. **Transparent Explainability & Specific Reasons**:
   - Generates granular, positive and negative factors explaining the decision:
     - Credit Bureau Reputation (CIBIL vs 750+ benchmark)
     - Debt-to-Income (DTI) and impact of existing EMI
     - Income Leverage Multiplier (LTI)
     - Total Declared Collateral Coverage vs Loan Principal
     - Liquid Emergency Bank Balance Cushion (months of EMI covered)
     - Employment Profile specifics (Salaried cashflow predictability vs Business commercial assets)
   - Actionable AI recommendations for the applicant (steps to improve credit or optimize loan tenure).

5. **MongoDB & Persistent Storage**:
   - Stores users, loan applications, ML predictions, and reasons in MongoDB (`loan_db` database).
   - **Built-in resilient fallback**: If MongoDB is not running locally, seamlessly persists into `local_db.json` without failing or crashing.

6. **Interactive Application History & Dashboard**:
   - Filter by All, Approved, Rejected, Salaried, Business.
   - Real-time search by applicant name or application reference ID.
   - Re-inspect past prediction breakdowns, confidence scores, and reasons anytime.
   - Interactive Loan EMI & Eligibility Estimator widget on the dashboard.
   - Printable / PDF exportable results.

---

## 🛠️ Tech Stack

- **Frontend**: React.js (Vite), Vanilla CSS with modern glassmorphism design system, Lucide Icons, Canvas-Confetti
- **Backend**: Python Flask REST API, Flask-CORS, PyJWT, Werkzeug
- **Machine Learning**: Scikit-Learn `RandomForestClassifier`, Joblib, Pandas, NumPy
- **Database**: PyMongo / MongoDB (with atomic local JSON fallback storage)

---

## 🚀 How to Run the Application

### 1. Backend (Flask Server)
```powershell
# Open terminal in project root
.\venv\Scripts\python.exe server.py
# Server will run on http://127.0.0.1:5000
```

### 2. Frontend (React Vite App)
```powershell
# In a new terminal:
cd frontend
npm run dev
# React application will open on http://localhost:3000
```

### 3. Retrain Random Forest Model (Optional)
```powershell
.\venv\Scripts\python.exe train_model.py
```
