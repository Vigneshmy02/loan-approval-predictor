from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Saved model and scaler-ah load panrom
model = joblib.load('loan_model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # 1. HTML form-la irundhu user inputs edukkurom
    income = float(request.form['income'])
    loan_amount = float(request.form['loan_amount'])
    cibil = float(request.form['cibil'])
    emp_self_employed = int(request.form['employment_type'])  # 0 = Salaried, 1 = Self-Employed

    # 2. Level 4-la panna adhe Feature Engineering step
    ratio = loan_amount / income

    # 3. Training data (X_train)-la irundha adhe exact column order-la DataFrame create panrom
    input_df = pd.DataFrame({
        'Applicant_Income_Lakhs': [income],
        'Loan_Amount_Lakhs': [loan_amount],
        'CIBIL_Score': [cibil],
        'Loan_to_Income_Ratio': [ratio],
        'Employment_Type_Self-Employed': [emp_self_employed]
    })

    # 4. Saved scaler vechu scale panni predict panrom
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1] * 100

    if prediction == 1:
        result = f"Loan Approved! (Approval Chance: {probability:.1f}%)"
    else:
        result = f"Loan Rejected (Approval Chance: {probability:.1f}%)"

    return render_template('index.html', prediction_text=result)

if __name__ == '__main__':
    app.run(debug=True, port=5001)
