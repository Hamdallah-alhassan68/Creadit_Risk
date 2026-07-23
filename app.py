from flask import Flask, render_template, request
import joblib
import pandas as pd
import sklearn
print(sklearn.__version__)


app = Flask(__name__)


# Load trained model
model = joblib.load("model/credit_risk_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get form values
    age = int(request.form["age"])
    income = float(request.form["income"])
    employment = float(request.form["employment"])
    loan_amount = float(request.form["loan_amount"])
    interest = float(request.form["interest"])
    credit_history = int(request.form["credit_history"])


    # Input validation
    if income <= 0:
        return "Income must be greater than zero"

    if loan_amount <= 0:
        return "Loan amount must be greater than zero"

    if interest < 0:
        return "Interest rate cannot be negative"

    if employment < 0:
        return "Employment length cannot be negative"

    if credit_history < 0:
        return "Credit history cannot be negative"


    # Calculate automatically
    loan_percent_income = loan_amount / income
    # Loan affordability assessment
    if loan_percent_income < 0.30:
       affordability = "Affordable"
    elif loan_percent_income < 0.50:
       affordability = "Moderate"
    else:
       affordability = "High Financial Burden"


    input_data = {

        "person_age": age,
        "person_income": income,
        "person_emp_length": employment,

        "loan_grade": int(request.form["loan_grade"]),

        "loan_amnt": loan_amount,

        "loan_int_rate": interest,

        "loan_percent_income": loan_percent_income,

        "cb_person_cred_hist_length": credit_history,


        "person_home_ownership_OTHER": 0,
        "person_home_ownership_OWN": 0,
        "person_home_ownership_RENT": 0,

        "loan_intent_EDUCATION": 0,
        "loan_intent_HOMEIMPROVEMENT": 0,
        "loan_intent_MEDICAL": 0,
        "loan_intent_PERSONAL": 0,
        "loan_intent_VENTURE": 0,

        "cb_person_default_on_file_Y": 0
    }

    # Home ownership
    home = request.form["home"]

    if home == "OTHER":
        input_data["person_home_ownership_OTHER"] = 1
    elif home == "OWN":
        input_data["person_home_ownership_OWN"] = 1
    elif home == "RENT":
        input_data["person_home_ownership_RENT"] = 1

    # Loan intent
    intent = request.form["intent"]

    if intent == "EDUCATION":
        input_data["loan_intent_EDUCATION"] = 1
    elif intent == "HOMEIMPROVEMENT":
        input_data["loan_intent_HOMEIMPROVEMENT"] = 1
    elif intent == "MEDICAL":
        input_data["loan_intent_MEDICAL"] = 1
    elif intent == "PERSONAL":
        input_data["loan_intent_PERSONAL"] = 1
    elif intent == "VENTURE":
        input_data["loan_intent_VENTURE"] = 1

    # Previous default
    if request.form["default"] == "Y":
        input_data["cb_person_default_on_file_Y"] = 1

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    # Make prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if probability < 0.10:
      result = "LOW RISK"
      recommendation = "Eligible for fast-track approval review."

    elif probability < 0.30:
      result = "NEEDS HUMAN REVIEW"
      recommendation = "Application requires additional assessment by a credit officer."

    else:
      result = "HIGH RISK"
      recommendation = "Application has a high default probability and requires careful review."
    if income <= 0:
        return "Invalid income"
        
    if loan_amount <= 0:
        return "Invalid loan amount"
        
    if interest < 0:
        return "Interest rate cannot be negative"

    # --- REMOVE OR COMMENT OUT THE PREMATURE RETURN THAT WAS HERE ---
    
    # Calculate baseline metrics
    monthly_income = income / 12
    estimated_payment = loan_amount / 36
    affordability_ratio = estimated_payment / monthly_income


    # Evaluate risk tier
    if affordability_ratio < 0.3: 
        affordability = "Affordable" 
    elif affordability_ratio < 0.5: 
        affordability = "Moderate" 
    else: 
        affordability = "High financial burden" 

    # Return data to Flask template
    return render_template(
    "dashboard.html",
    result=result,
    probability=round(probability * 100, 2),
    loan_percent=round(loan_percent_income * 100, 2),
    affordability=affordability,
    recommendation=recommendation
)


import pandas as pd
import matplotlib.pyplot as plt


feature_importance = pd.read_csv(
    "feature_importance1.csv"
)


plt.figure(figsize=(10,6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")

plt.tight_layout()

plt.savefig(
    "static/feature_importance.png"
)

plt.close()

if __name__ == "__main__":
    app.run(debug=True)