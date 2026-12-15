import os
import re
import sys
# Automatically ensure venv site-packages are in sys.path
_site_pkg = os.path.abspath(os.path.join(os.path.dirname(__file__), "venv", "Lib", "site-packages"))
if os.path.exists(_site_pkg) and _site_pkg not in sys.path:
    sys.path.insert(0, _site_pkg)

import json
import datetime
import functools
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash
import jwt

from storage import storage
from explainer import analyze_financial_factors, calculate_emi

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

JWT_SECRET = os.getenv("JWT_SECRET", "super-secret-key-loan-prediction-2026")
JWT_ALGORITHM = "HS256"

# Load Trained Random Forest Model
MODEL_PATH = "loan_rf_model.pkl"
rf_payload = None

def load_model():
    global rf_payload
    if os.path.exists(MODEL_PATH):
        try:
            rf_payload = joblib.load(MODEL_PATH)
            print(f"[Model] Successfully loaded Random Forest model from {MODEL_PATH}")
        except Exception as e:
            print(f"[Model] Error loading model: {e}")
    else:
        print(f"[Model] Model file {MODEL_PATH} not found. Please run train_model.py first.")

load_model()



# ================== JWT AUTH HELPERS ==================
def generate_token(user_id, email, name):
    payload = {
        "user_id": user_id,
        "email": email,
        "name": name,
        "exp": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=7)
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

def token_required(f):
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        auth_header = request.headers.get("Authorization")
        if not auth_header:
            return jsonify({"error": "Authorization token required"}), 401
        
        parts = auth_header.split()
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return jsonify({"error": "Invalid token header format"}), 401
        
        token = parts[1]
        try:
            payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
            user = storage.find_user_by_id(payload["user_id"])
            if not user:
                return jsonify({"error": "User account not found"}), 401
            request.current_user = user
        except jwt.ExpiredSignatureError:
            return jsonify({"error": "Authentication token expired. Please login again."}), 401
        except Exception as e:
            return jsonify({"error": f"Invalid token: {str(e)}"}), 401

        return f(*args, **kwargs)
    return decorated

# ================== AUTH ENDPOINTS ==================
@app.route("/api/auth/register", methods=["POST"])
def register():
    data = request.get_json() or {}
    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")
    mobile = data.get("mobile", "").strip()

    if not name or len(name) < 2:
        return jsonify({"error": "Full name is required (minimum 2 characters)"}), 400
    if not email or "@" not in email:
        return jsonify({"error": "Valid email address is required"}), 400
    if not password or len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400
    if mobile and (not mobile.isdigit() or len(mobile) != 10):
        return jsonify({"error": "Mobile number must be a valid 10-digit number"}), 400

    existing = storage.find_user_by_email(email)
    if existing:
        return jsonify({"error": "This email is already registered. Please sign in."}), 409

    hashed_pw = generate_password_hash(password)
    new_user, err = storage.save_user({
        "name": name,
        "email": email,
        "mobile": mobile,
        "password_hash": hashed_pw,
        "role": "applicant"
    })

    if err or not new_user:
        return jsonify({"error": err or "Failed to register user"}), 500

    token = generate_token(new_user["id"], new_user["email"], new_user["name"])
    return jsonify({
        "message": "User registered successfully",
        "token": token,
        "user": new_user
    }), 201

@app.route("/api/auth/login", methods=["POST"])
def login():
    data = request.get_json() or {}
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")

    if not email or not password:
        return jsonify({"error": "Email and password are required"}), 400

    user = storage.find_user_by_email(email)
    if not user:
        return jsonify({"error": "Invalid email or password."}), 401

    if not check_password_hash(user.get("password_hash", ""), password):
        return jsonify({"error": "Invalid email or password."}), 401

    token = generate_token(user["id"], user["email"], user["name"])
    safe_user = {k: v for k, v in user.items() if k not in ["password_hash", "_id"]}

    return jsonify({
        "message": "Login successful",
        "token": token,
        "user": safe_user
    }), 200

@app.route("/api/auth/me", methods=["GET"])
@token_required
def get_current_user():
    return jsonify({"user": request.current_user}), 200

# ================== PREDICTION & LOAN ENDPOINTS ==================
@app.route("/api/loan/predict", methods=["POST"])
@token_required
def predict_loan():
    global rf_payload
    if not rf_payload or "model" not in rf_payload:
        load_model()
        if not rf_payload:
            return jsonify({"error": "Random Forest model is not available. Please ensure train_model.py has run."}), 500

    data = request.get_json() or {}
    user = request.current_user

    try:
        # Extract inputs
        applicant_name = str(data.get("applicant_name") or user.get("name") or "Applicant").strip()
        age = int(data.get("age", 30))
        education_str = str(data.get("education", "Graduate")).strip()
        employment_type = str(data.get("employment_type", "Salaried")).strip()
        company_or_business = str(data.get("company_or_business", "")).strip()
        no_of_dependents = int(data.get("no_of_dependents", 1))
        
        def parse_currency(val, default=0.0):
            if val is None or val == "":
                return default
            if isinstance(val, (int, float)):
                return float(val)
            raw_str = str(val).strip()
            is_negative = raw_str.startswith("-")
            cleaned = re.sub(r"[^\d.]", "", raw_str)
            if not cleaned:
                return default
            try:
                num = float(cleaned)
                return -num if is_negative else num
            except (ValueError, TypeError):
                return default

        income_annum = parse_currency(data.get("income_annum", 0))
        loan_amount = parse_currency(data.get("loan_amount", 0))
        loan_term = float(data.get("loan_term", 5)) # In years
        cibil_score = float(data.get("cibil_score", 650))
        existing_emi = parse_currency(data.get("existing_emi", 0))
        loan_purpose = str(data.get("loan_purpose", "Personal Loan")).strip()

        residential_assets = parse_currency(data.get("residential_assets_value", 0))
        commercial_assets = parse_currency(data.get("commercial_assets_value", 0))
        luxury_assets = parse_currency(data.get("luxury_assets_value", 0))
        bank_asset = parse_currency(data.get("bank_asset_value", 0))

        # Validations with aligned ranges
        # 1. Annual Income: Min ₹12,00,000 to Max ₹2,00,00,000
        MIN_INCOME = 1200000
        MAX_INCOME = 20000000
        if income_annum < MIN_INCOME or income_annum > MAX_INCOME:
            return jsonify({
                "error": "Annual Income must be between ₹12,00,000 (12 Lakh) and ₹2,00,00,000 (2 Crore)."
            }), 400

        # 2. Loan Amount: Min ₹5,00,000 to Max ₹1,00,00,000
        MIN_LOAN = 500000
        MAX_LOAN = 10000000
        if loan_amount < MIN_LOAN or loan_amount > MAX_LOAN:
            return jsonify({
                "error": "Loan Amount must be between ₹5,00,000 (5 Lakh) and ₹1,00,00,000 (1 Crore)."
            }), 400

        if cibil_score < 300 or cibil_score > 900:
            return jsonify({"error": "CIBIL / Credit score must be between 300 and 900."}), 400

        # Mapping for the model
        # education: Graduate -> 1, Not Graduate -> 0
        education_code = 1 if "graduate" in education_str.lower() and "not" not in education_str.lower() else 0
        
        # self_employed: Business / Self-employed -> 1, Salaried -> 0
        is_self_employed = 1 if employment_type.lower() in ["business", "self-employed", "yes"] else 0

        # Construct dataframe matching feature_cols
        feature_dict = {
            "no_of_dependents": no_of_dependents,
            "education": education_code,
            "self_employed": is_self_employed,
            "income_annum": income_annum,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "cibil_score": cibil_score,
            "residential_assets_value": residential_assets,
            "commercial_assets_value": commercial_assets,
            "luxury_assets_value": luxury_assets,
            "bank_asset_value": bank_asset
        }

        X_input = pd.DataFrame([feature_dict])[rf_payload["feature_cols"]]

        model = rf_payload["model"]
        prediction_val = int(model.predict(X_input)[0])
        probabilities = model.predict_proba(X_input)[0]
        # Class 1 is Approved
        approved_prob = float(probabilities[1])

        # Analyze financial factors and generate transparent reasons
        analysis = analyze_financial_factors({
            **feature_dict,
            "employment_type": employment_type,
            "existing_emi": existing_emi
        }, model_prob=approved_prob, model_prediction=prediction_val)

        # Assemble application record for MongoDB
        application_record = {
            "user_id": user["id"],
            "user_email": user["email"],
            "applicant_name": applicant_name,
            "age": age,
            "education": education_str,
            "employment_type": employment_type,
            "company_or_business": company_or_business,
            "no_of_dependents": no_of_dependents,
            "income_annum": income_annum,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "loan_purpose": loan_purpose,
            "existing_emi": existing_emi,
            "cibil_score": cibil_score,
            "residential_assets_value": residential_assets,
            "commercial_assets_value": commercial_assets,
            "luxury_assets_value": luxury_assets,
            "bank_asset_value": bank_asset,
            "prediction": {
                "status": analysis["status"],
                "probability": analysis["probability"],
                "approval_probability_pct": analysis["approval_probability_pct"],
                "rejection_probability_pct": analysis["rejection_probability_pct"],
                "risk_tier": analysis["risk_tier"]
            },
            "metrics": analysis["calculated_metrics"],
            "reasons": analysis["reasons"],
            "recommendations": analysis["recommendations"]
        }

        # Save to database (MongoDB or local persistent fallback)
        saved_app = storage.save_application(application_record)

        return jsonify({
            "message": "Loan evaluation completed successfully",
            "application": saved_app
        }), 200

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route("/api/loan/applications", methods=["GET"])
@token_required
def get_user_applications():
    user = request.current_user
    apps = storage.get_user_applications(user["id"])
    return jsonify({"applications": apps}), 200

@app.route("/api/loan/applications/<app_id>", methods=["GET"])
@token_required
def get_single_application(app_id):
    user = request.current_user
    app_data = storage.get_application_by_id(app_id, user_id=user["id"])
    if not app_data:
        return jsonify({"error": "Application not found"}), 404
    return jsonify({"application": app_data}), 200

@app.route("/api/loan/stats", methods=["GET"])
@token_required
def get_stats():
    user = request.current_user
    stats = storage.get_user_stats(user["id"])
    return jsonify({"stats": stats}), 200

# ================== SYSTEM & MODEL METADATA ==================
@app.route("/api/model/info", methods=["GET"])
def get_model_info():
    global rf_payload
    if not rf_payload:
        load_model()
    
    if not rf_payload:
        return jsonify({"error": "Model not loaded"}), 500

    return jsonify({
        "model_type": "RandomForestClassifier",
        "metrics": rf_payload.get("metrics", {}),
        "features": rf_payload.get("feature_cols", []),
        "feature_importances": rf_payload.get("feature_importances", {}),
        "benchmarks": rf_payload.get("benchmarks", {})
    }), 200

@app.route("/api/health", methods=["GET"])
def health():
    db_status = storage.get_status()
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "database": db_status,
        "model_loaded": rf_payload is not None
    }), 200

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    print(f"Starting Flask server on http://localhost:{port}")
    # use_reloader=False avoids WinError 10038 on Python 3.13 + Windows
    app.run(host="0.0.0.0", port=port, debug=True, use_reloader=False)
