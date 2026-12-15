import math

def format_indian_currency(amount):
    """Formats a numeric value in Indian currency style (e.g., ₹12,00,000)."""
    try:
        val = int(round(float(amount)))
    except (ValueError, TypeError):
        return "₹0"
    sign = "-" if val < 0 else ""
    s = str(abs(val))
    if len(s) <= 3:
        return f"{sign}₹{s}"
    last_three = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.append(rest)
    formatted = ",".join(reversed(parts)) + "," + last_three
    return f"{sign}₹{formatted}"

def calculate_emi(principal, annual_interest_rate_pct, tenure_years):
    """Calculates standard monthly EMI."""
    if tenure_years <= 0 or principal <= 0:
        return 0.0
    r = (annual_interest_rate_pct / 100.0) / 12.0
    n = tenure_years * 12
    try:
        emi = (principal * r * math.pow(1 + r, n)) / (math.pow(1 + r, n) - 1)
        return round(emi, 2)
    except Exception:
        return round(principal / (tenure_years * 12), 2)

def analyze_financial_factors(data, model_prob, model_prediction):
    """
    Evaluates financial indicators and generates transparent, explainable reasons
    tailored for both Salaried and Business/Self-Employed applicants.
    """
    income_annum = float(data.get("income_annum", 0))
    monthly_income = income_annum / 12.0 if income_annum > 0 else 1.0
    loan_amount = float(data.get("loan_amount", 0))
    loan_term = float(data.get("loan_term", 1))
    cibil_score = float(data.get("cibil_score", 300))
    existing_emi = float(data.get("existing_emi", 0))
    employment_type = data.get("employment_type", "Salaried")
    
    residential_assets = float(data.get("residential_assets_value", 0))
    commercial_assets = float(data.get("commercial_assets_value", 0))
    luxury_assets = float(data.get("luxury_assets_value", 0))
    bank_asset = float(data.get("bank_asset_value", 0))

    total_assets = residential_assets + commercial_assets + luxury_assets + bank_asset
    
    # Financial Ratios
    # Standard home/personal/business loan estimated interest rate ~ 10.5%
    estimated_new_emi = calculate_emi(loan_amount, 10.5, loan_term)
    total_monthly_emi = existing_emi + estimated_new_emi
    dti_pct = round((total_monthly_emi / monthly_income) * 100, 2) if monthly_income > 0 else 100.0
    existing_dti_pct = round((existing_emi / monthly_income) * 100, 2) if monthly_income > 0 else 0.0
    lti_ratio = round(loan_amount / income_annum, 2) if income_annum > 0 else 99.0
    asset_coverage_ratio = round(total_assets / loan_amount, 2) if loan_amount > 0 else 0.0
    liquid_months_cushion = round(bank_asset / total_monthly_emi, 1) if total_monthly_emi > 0 else 0.0

    # Risk Tier
    if model_prediction == 1 and model_prob >= 0.70:
        risk_tier = "LOW RISK"
    elif model_prediction == 1:
        risk_tier = "MODERATE RISK"
    elif model_prob >= 0.35:
        risk_tier = "ELEVATED RISK"
    else:
        risk_tier = "HIGH RISK"

    reasons = []
    recommendations = []

    # 1. CIBIL / CREDIT SCORE ANALYSIS (Highest impact in ML feature importance)
    if cibil_score >= 750:
        reasons.append({
            "category": "Credit Score",
            "type": "positive",
            "impact": "High Positive",
            "title": f"Outstanding Credit Score ({int(cibil_score)})",
            "description": f"Credit bureau score of {int(cibil_score)} surpasses the prime bank threshold (750+), evidencing reliable historical credit repayment discipline.",
            "metric": f"{int(cibil_score)} / 900",
            "benchmark": ">= 750 (Excellent)"
        })
    elif cibil_score >= 650:
        reasons.append({
            "category": "Credit Score",
            "type": "positive" if model_prediction == 1 else "neutral",
            "impact": "Moderate",
            "title": f"Good Credit Rating ({int(cibil_score)})",
            "description": f"CIBIL score of {int(cibil_score)} is within the standard lending eligibility window, demonstrating acceptable creditworthiness.",
            "metric": f"{int(cibil_score)} / 900",
            "benchmark": "650 - 749 (Good)"
        })
    elif cibil_score >= 550:
        reasons.append({
            "category": "Credit Score",
            "type": "negative",
            "impact": "High Negative",
            "title": f"Sub-Optimal Credit Score ({int(cibil_score)})",
            "description": f"Score of {int(cibil_score)} indicates past payment delays or high revolving utilization, increasing perceived underwriting risk.",
            "metric": f"{int(cibil_score)} / 900",
            "benchmark": "< 650 (High Risk)"
        })
        recommendations.append("Clear all past overdue card balances and ensure 100% on-time EMI repayments for 6+ months to rebuild your CIBIL above 750.")
    else:
        reasons.append({
            "category": "Credit Score",
            "type": "negative",
            "impact": "Critical Risk Factor",
            "title": f"Poor Credit History (CIBIL {int(cibil_score)})",
            "description": f"A CIBIL score of {int(cibil_score)} reflects severe credit default probability according to banking algorithms.",
            "metric": f"{int(cibil_score)} / 900",
            "benchmark": "< 550 (Severe Risk)"
        })
        recommendations.append("Obtain an official credit bureau report to check for reporting errors, clear settled accounts, and avoid fresh unsecured loan inquiries.")

    # 2. DEBT-TO-INCOME (DTI) & EXISTING EMI BURDEN
    if dti_pct <= 35:
        reasons.append({
            "category": "Debt Burden & Cashflow",
            "type": "positive",
            "impact": "High Positive",
            "title": f"Healthy Debt-to-Income Ratio ({dti_pct}%)",
            "description": f"Combined monthly obligation ({format_indian_currency(total_monthly_emi)}, including existing EMI of {format_indian_currency(existing_emi)}) utilizes only {dti_pct}% of monthly income, ensuring ample debt servicing room.",
            "metric": f"{dti_pct}%",
            "benchmark": "< 35% (Comfortable)"
        })
    elif dti_pct <= 50:
        reasons.append({
            "category": "Debt Burden & Cashflow",
            "type": "neutral",
            "impact": "Moderate",
            "title": f"Moderate Debt Burden ({dti_pct}%)",
            "description": f"Total monthly debt servicing requires {dti_pct}% of income (existing EMI: {format_indian_currency(existing_emi)}). Meets acceptable banking tolerance limits.",
            "metric": f"{dti_pct}%",
            "benchmark": "35% - 50% (Manageable)"
        })
        if existing_emi > 0:
            recommendations.append(f"Consider pre-closing your existing loan obligations ({format_indian_currency(existing_emi)}/mo) to free up higher borrowing capacity.")
    else:
        reasons.append({
            "category": "Debt Burden & Cashflow",
            "type": "negative",
            "impact": "High Negative",
            "title": f"High Debt-to-Income Ratio ({dti_pct}%)",
            "description": f"Existing EMI of {format_indian_currency(existing_emi)} plus prospective EMI of {format_indian_currency(estimated_new_emi)} consumes {dti_pct}% of monthly income, exceeding safe debt thresholds (>50%).",
            "metric": f"{dti_pct}%",
            "benchmark": "> 50% (Excessive)"
        })
        recommendations.append(f"Consolidate or pay off existing monthly EMIs (currently {format_indian_currency(existing_emi)}/month) before applying to lower your debt burden below 40%.")

    # 3. LOAN-TO-INCOME (LTI) MULTIPLIER
    if lti_ratio <= 2.5:
        reasons.append({
            "category": "Income Leverage",
            "type": "positive",
            "impact": "Positive",
            "title": f"Conservative Loan Sizing ({lti_ratio}x Annual Income)",
            "description": f"Requested loan amount of {format_indian_currency(loan_amount)} represents {lti_ratio}x your annual earnings ({format_indian_currency(income_annum)}), indicating manageable leverage.",
            "metric": f"{lti_ratio}x",
            "benchmark": "< 2.5x (Safe)"
        })
    elif lti_ratio <= 4.0:
        reasons.append({
            "category": "Income Leverage",
            "type": "neutral",
            "impact": "Neutral",
            "title": f"Moderate Income Leverage ({lti_ratio}x)",
            "description": f"Loan amount is {lti_ratio} times your annual income. Typical for multi-year vehicle, business or property financing.",
            "metric": f"{lti_ratio}x",
            "benchmark": "2.5x - 4.0x"
        })
    else:
        reasons.append({
            "category": "Income Leverage",
            "type": "negative",
            "impact": "Moderate Negative",
            "title": f"High Loan-to-Income Multiplier ({lti_ratio}x)",
            "description": f"Requested loan amount of {format_indian_currency(loan_amount)} is {lti_ratio}x your declared annual income ({format_indian_currency(income_annum)}), stretching repayment capacity.",
            "metric": f"{lti_ratio}x",
            "benchmark": "> 4.0x (High Leverage)"
        })
        recommendations.append("Consider requesting a smaller principal or adding a co-borrower to increase total household qualifying income.")

    # 4. COLLATERAL & ASSET BACKING
    if asset_coverage_ratio >= 1.5:
        reasons.append({
            "category": "Asset Coverage",
            "type": "positive",
            "impact": "High Positive",
            "title": f"Robust Asset Collateral ({asset_coverage_ratio}x Coverage)",
            "description": f"Total declared tangible assets ({format_indian_currency(total_assets)}) exceed the loan amount by {asset_coverage_ratio} times, providing substantial collateral safety.",
            "metric": f"{asset_coverage_ratio}x",
            "benchmark": ">= 1.5x (Strong)"
        })
    elif asset_coverage_ratio >= 1.0:
        reasons.append({
            "category": "Asset Coverage",
            "type": "positive",
            "impact": "Moderate Positive",
            "title": f"Adequate Asset Backing ({asset_coverage_ratio}x Coverage)",
            "description": f"Declared assets of {format_indian_currency(total_assets)} fully match the requested loan amount of {format_indian_currency(loan_amount)}.",
            "metric": f"{asset_coverage_ratio}x",
            "benchmark": "1.0x - 1.5x (Adequate)"
        })
    else:
        reasons.append({
            "category": "Asset Coverage",
            "type": "negative",
            "impact": "Negative",
            "title": f"Under-Collateralized Asset Position ({asset_coverage_ratio}x)",
            "description": f"Total declared assets ({format_indian_currency(total_assets)}) are less than the requested loan principal of {format_indian_currency(loan_amount)}.",
            "metric": f"{asset_coverage_ratio}x",
            "benchmark": "< 1.0x (Deficit)"
        })
        recommendations.append("Pledge additional residential or commercial property documents to strengthen collateral backing.")

    # 5. EMPLOYMENT PROFILE SPECIFIC REASON
    if employment_type.lower() in ["business", "self-employed"]:
        if commercial_assets > 0:
            reasons.append({
                "category": "Employment & Business Profile",
                "type": "positive",
                "impact": "Positive",
                "title": "Established Business Asset Base",
                "description": f"Business applicant with declared commercial asset holdings of {format_indian_currency(commercial_assets)}, demonstrating business scale and capital investment.",
                "metric": f"{format_indian_currency(commercial_assets)}",
                "benchmark": "Commercial assets recorded"
            })
        else:
            reasons.append({
                "category": "Employment & Business Profile",
                "type": "neutral",
                "impact": "Neutral",
                "title": "Business / Self-Employed Applicant",
                "description": "Enterprise cash flows and declared annual turnover evaluated through machine learning revenue models.",
                "metric": f"{employment_type}",
                "benchmark": "Self-Employed Underwriting"
            })
            if model_prediction == 0:
                recommendations.append("Provide 2-3 years of audited GST returns and commercial asset documentation to verify enterprise cashflow stability.")
    else:
        # Salaried
        reasons.append({
            "category": "Employment & Profile",
            "type": "positive" if cibil_score >= 650 else "neutral",
            "impact": "Positive",
            "title": "Salaried Professional Profile",
            "description": f"Regular structured monthly compensation ({format_indian_currency(monthly_income)}/mo) provides predictable recurring cash flows for EMI servicing.",
            "metric": f"{format_indian_currency(monthly_income)}/mo",
            "benchmark": "Predictable Cashflow"
        })

    # 6. LIQUID BANK RESERVE CUSHION
    if liquid_months_cushion >= 6:
        reasons.append({
            "category": "Liquidity Cushion",
            "type": "positive",
            "impact": "Positive",
            "title": f"Substantial Emergency Liquidity ({liquid_months_cushion} Mos)",
            "description": f"Declared bank deposits of {format_indian_currency(bank_asset)} can cover approximately {liquid_months_cushion} months of total debt obligations.",
            "metric": f"{liquid_months_cushion} months",
            "benchmark": ">= 6 months cushion"
        })
    elif liquid_months_cushion < 2 and total_monthly_emi > 0:
        reasons.append({
            "category": "Liquidity Cushion",
            "type": "negative" if model_prediction == 0 else "neutral",
            "impact": "Minor Negative",
            "title": "Lean Liquid Bank Reserves",
            "description": f"Bank liquid balances ({format_indian_currency(bank_asset)}) offer less than 2 months of debt repayment coverage in case of cash flow shocks.",
            "metric": f"{liquid_months_cushion} months",
            "benchmark": ">= 3 months recommended"
        })
        recommendations.append("Maintain at least 3 to 6 months of EMI in liquid bank accounts or fixed deposits as an emergency buffer.")

    # General recommendations if approved
    if model_prediction == 1:
        if not recommendations:
            recommendations.append("Set up automated recurring NACH mandate for timely monthly EMI deduction to preserve your high credit standing.")
            recommendations.append("Avoid opening multiple new credit cards or taking short-term loans during the loan disbursement period.")

    return {
        "status": "APPROVED" if model_prediction == 1 else "REJECTED",
        "probability": round(float(model_prob), 4),
        "approval_probability_pct": round(float(model_prob) * 100, 1),
        "rejection_probability_pct": round((1.0 - float(model_prob)) * 100, 1),
        "risk_tier": risk_tier,
        "calculated_metrics": {
            "monthly_income": round(monthly_income, 2),
            "estimated_new_emi": round(estimated_new_emi, 2),
            "existing_emi": round(existing_emi, 2),
            "total_monthly_obligation": round(total_monthly_emi, 2),
            "dti_ratio_pct": dti_pct,
            "lti_ratio": lti_ratio,
            "total_assets": round(total_assets, 2),
            "asset_coverage_ratio": asset_coverage_ratio,
            "liquid_months_cushion": liquid_months_cushion
        },
        "reasons": reasons,
        "recommendations": recommendations
    }
