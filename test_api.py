import sys
import os
_site_pkg = os.path.abspath(os.path.join(os.path.dirname(__file__), "venv", "Lib", "site-packages"))
if os.path.exists(_site_pkg) and _site_pkg not in sys.path:
    sys.path.insert(0, _site_pkg)

import requests
import json

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import time
import uuid

base_url = "http://127.0.0.1:5000/api"
vite_url = "http://localhost:3000"

print("Checking React Vite Frontend...")
r_fe = requests.get(vite_url)
print("Vite Frontend Status:", r_fe.status_code)

print("Checking Vite Proxy to Flask...")
r_proxy = requests.get(f"{vite_url}/api/health")
print("Proxy Health Status:", r_proxy.status_code, r_proxy.json().get("status"))

# 1. Test Auth Flows (Cases A - E)
test_email = f"applicant_{uuid.uuid4().hex[:8]}@example.com"
test_password = "SecurePassword123"

# Case A: New email -> Register -> Token returned for direct dashboard access
print(f"\n[Case A] Testing Registration for {test_email}...")
reg_res = requests.post(f"{base_url}/auth/register", json={
    "name": "Vikram Sharma",
    "email": test_email,
    "mobile": "9876543210",
    "password": test_password
})
print("Register status:", reg_res.status_code)
assert reg_res.status_code == 201, reg_res.text
assert "token" in reg_res.json(), "Expected token on registration"

# Case B: Same email again -> Error message + 409
print("\n[Case B] Testing Duplicate Registration...")
dup_res = requests.post(f"{base_url}/auth/register", json={
    "name": "Vikram Sharma",
    "email": test_email,
    "mobile": "9876543210",
    "password": test_password
})
print("Duplicate register status:", dup_res.status_code, dup_res.json())
assert dup_res.status_code == 409, dup_res.text
assert dup_res.json().get("error") == "This email is already registered. Please sign in."

# Case D: Existing email + wrong password -> "Invalid email or password."
print("\n[Case D] Testing Wrong Password Login...")
bad_login = requests.post(f"{base_url}/auth/login", json={
    "email": test_email,
    "password": "WrongPassword999"
})
print("Wrong password status:", bad_login.status_code, bad_login.json())
assert bad_login.status_code == 401
assert bad_login.json().get("error") == "Invalid email or password."

# Case C: Existing email + correct password -> Login
print("\n[Case C] Testing Valid Login...")
login_res = requests.post(f"{base_url}/auth/login", json={
    "email": test_email,
    "password": test_password
})
print("Login status:", login_res.status_code)
assert login_res.status_code == 200, login_res.text
token = login_res.json()["token"]
headers = {"Authorization": f"Bearer {token}"}

# Case E: Session verification (/api/auth/me)
print("\n[Case E] Testing Session Restore (/api/auth/me)...")
me_res = requests.get(f"{base_url}/auth/me", headers=headers)
assert me_res.status_code == 200, me_res.text
assert me_res.json()["user"]["email"] == test_email

# 2. Test Predict with High-approval Salaried (using formatted strings to test currency parsing)
print("\nTesting Loan Predict (Salaried with formatted currency)...")
app_payload = {
    "applicant_name": "Vikram Sharma",
    "age": 34,
    "education": "Graduate",
    "employment_type": "Salaried",
    "company_or_business": "Tata Consultancy Services",
    "no_of_dependents": 2,
    "income_annum": "₹25,00,000",
    "loan_amount": "₹50,00,000",
    "loan_term": 10,
    "cibil_score": 790,
    "existing_emi": "₹20,000",
    "loan_purpose": "Home Loan",
    "residential_assets_value": "₹80,00,000",
    "commercial_assets_value": 0,
    "luxury_assets_value": "₹20,00,000",
    "bank_asset_value": "₹30,00,000"
}

pred_res = requests.post(f"{base_url}/loan/predict", json=app_payload, headers=headers)
print("Predict status:", pred_res.status_code)
assert pred_res.status_code == 200, pred_res.text
data = pred_res.json()["application"]
print("Prediction Status:", data["prediction"]["status"])
print("Approval Probability:", data["prediction"]["approval_probability_pct"], "%")
print("Risk Tier:", data["prediction"]["risk_tier"])
print("Total Reasons:", len(data["reasons"]))
for r in data["reasons"]:
    print(f"  - [{r['type'].upper()}] {r['title']}: {r['description']}")
print("Recommendations:", data["recommendations"])

# 3. Test Predict with Business applicant
print("\nTesting Loan Predict (Business)...")
biz_payload = {
    "applicant_name": "Rajesh Gupta",
    "age": 42,
    "education": "Graduate",
    "employment_type": "Business",
    "company_or_business": "Gupta Enterprises & Exports",
    "no_of_dependents": 3,
    "income_annum": 10000000,
    "loan_amount": 7500000,
    "loan_term": 8,
    "cibil_score": 820,
    "existing_emi": 35000,
    "loan_purpose": "Business Expansion",
    "residential_assets_value": 15000000,
    "commercial_assets_value": 20000000,
    "luxury_assets_value": 10000000,
    "bank_asset_value": 8000000
}
pred_res2 = requests.post(f"{base_url}/loan/predict", json=biz_payload, headers=headers)
print("Predict status (Biz):", pred_res2.status_code)
assert pred_res2.status_code == 200, pred_res2.text
data2 = pred_res2.json()["application"]
print("Biz Prediction Status:", data2["prediction"]["status"], f"({data2['prediction']['approval_probability_pct']}%)")

# 4. Test Predict with Risky applicant (Low CIBIL)
print("\nTesting Loan Predict (Low CIBIL Rejection)...")
risky_payload = {
    "applicant_name": "Sunil Verma",
    "age": 28,
    "education": "Not Graduate",
    "employment_type": "Salaried",
    "company_or_business": "Freelance",
    "no_of_dependents": 4,
    "income_annum": 1500000,
    "loan_amount": 8500000,
    "loan_term": 15,
    "cibil_score": 410,
    "existing_emi": 30000,
    "loan_purpose": "Personal Loan",
    "residential_assets_value": 1000000,
    "commercial_assets_value": 0,
    "luxury_assets_value": 500000,
    "bank_asset_value": 300000
}
pred_res3 = requests.post(f"{base_url}/loan/predict", json=risky_payload, headers=headers)
assert pred_res3.status_code == 200, pred_res3.text
data3 = pred_res3.json()["application"]
print("Risky Prediction Status:", data3["prediction"]["status"], f"({data3['prediction']['approval_probability_pct']}% approval)")
print("Rejection reasons count:", sum(1 for r in data3["reasons"] if r["type"] == "negative"))

# 4b. Test Range Validation Rejections (Under/Over Limits)
print("\nTesting Range Validations...")
# Test income < 12,00,000
bad_income_res = requests.post(f"{base_url}/loan/predict", json={**app_payload, "income_annum": 800000}, headers=headers)
assert bad_income_res.status_code == 400, "Should reject income < 12,00,000"
print("✓ Successfully rejected low income (< 12L):", bad_income_res.json()["error"])

# Test income > 2,00,00,000
bad_income_high = requests.post(f"{base_url}/loan/predict", json={**app_payload, "income_annum": 25000000}, headers=headers)
assert bad_income_high.status_code == 400, "Should reject income > 2,00,00,000"
print("✓ Successfully rejected high income (> 2Cr):", bad_income_high.json()["error"])

# Test loan_amount < 5,00,000
bad_loan_low = requests.post(f"{base_url}/loan/predict", json={**app_payload, "loan_amount": 300000}, headers=headers)
assert bad_loan_low.status_code == 400, "Should reject loan < 5,00,000"
print("✓ Successfully rejected low loan (< 5L):", bad_loan_low.json()["error"])

# Test loan_amount > 1,00,00,000
bad_loan_high = requests.post(f"{base_url}/loan/predict", json={**app_payload, "loan_amount": 15000000}, headers=headers)
assert bad_loan_high.status_code == 400, "Should reject loan > 1,00,00,000"
print("✓ Successfully rejected high loan (> 1Cr):", bad_loan_high.json()["error"])

# 5. Test History
print("\nTesting Applications History...")
hist_res = requests.post if False else requests.get(f"{base_url}/loan/applications", headers=headers)
print("History count:", len(hist_res.json()["applications"]))

# 6. Test Stats
stats_res = requests.get(f"{base_url}/loan/stats", headers=headers)
print("Stats:", stats_res.json()["stats"])
print("\nALL BACKEND API TESTS PASSED PERFECTLY!")
