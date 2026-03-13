import joblib
import pandas as pd
import pickle

# Load ML models and transformers
try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    feature_columns = joblib.load("feature_columns.pkl")
except FileNotFoundError:
    print("Model files not found. Ensure train_model.py has been run.")
    model, scaler, feature_columns = None, None, []

def emi_calculator(principal, annual_rate, time_months):
    if principal <= 0 or annual_rate < 0 or time_months <= 0:
        return 0
    if annual_rate == 0:
        return round(principal / time_months, 2)
    
    r = (annual_rate / 12) / 100
    emi = principal * r * ((1 + r)**time_months) / (((1 + r)**time_months) - 1)
    return round(emi, 2)

def predict_default_prob(input_data):
    if model is None or scaler is None:
        return "Models not loaded."
        
    temp = input_data.copy() if isinstance(input_data, dict) else input_data.to_dict()
    input_df = pd.DataFrame([temp])
    
    # Fill missing columns and reorder to match training data
    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[feature_columns]
    
    input_scaled = scaler.transform(input_df)
    prob = model.predict_proba(input_scaled)[0][1]
    return prob

def safe_loan_prediction(data, threshold=0.2):
    prob = predict_default_prob(data)
    if prob <= threshold:
        return {
            "Message": "Loan appears safe.", 
            "Max_Safe_Loan": data['LoanAmount'], 
            "Max_Safe_EMI": emi_calculator(data['LoanAmount'], data['InterestRate'], data['LoanTerm'])
        }
    
    # Heuristic: Check 80%, 60%, and 40% of requested amount
    temp_data = data.copy()
    for factor in [0.8, 0.6, 0.4]:
        temp_data['LoanAmount'] = data['LoanAmount'] * factor
        if predict_default_prob(temp_data) <= threshold:
            safe_amt = round(temp_data['LoanAmount'], 2)
            return {
                "Message": "High risk! Consider a lower amount.",
                "Max_Safe_Loan": safe_amt,
                "Max_Safe_EMI": emi_calculator(safe_amt, data['InterestRate'], data['LoanTerm'])
            }
            
    return {"Message": "Applicant unlikely to qualify.", "Max_Safe_Loan": 0, "Max_Safe_EMI": 0}