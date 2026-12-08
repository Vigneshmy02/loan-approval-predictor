cat << 'EOF' > README.md
# Bank Loan Approval Predictor (End-to-End ML + Flask)

An end-to-end Machine Learning classification web app that predicts whether a bank loan application will be **Approved** or **Rejected** along with the approval probability percentage.

## Workflow (Level 1 to Level 7)
- **Data Cleaning & Preprocessing:** Median imputation for missing `CIBIL_Score` and duplicate removal.
- **Feature Engineering:** Created `Loan_to_Income_Ratio` (`Loan_Amount_Lakhs / Applicant_Income_Lakhs`).
- **Encoding, Stratified Split & Scaling:** One-Hot Encoding (`drop_first=True`), stratified train-test split, and `StandardScaler` fit strictly on training data.
- **Model & Deployment:** Trained a `LogisticRegression` classifier, serialized artifacts via `joblib`, and served real-time predictions with **Python Flask**.

## Run Locally
```bash
pip install -r requirements.txt
python app.py
