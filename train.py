import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 1. Data & Cleaning
data = {
    'Applicant_Income_Lakhs': [6.0, 12.0, 4.5, 15.0, 8.0, 3.5, 10.0, 18.0, 5.0, 9.5, 14.0, 4.0, 11.0, 7.5, 16.0, 5.5, 13.0, 6.5, 8.5, 12.0],
    'Loan_Amount_Lakhs':      [15.0, 20.0, 18.0, 25.0, 12.0, 14.0, 18.0, 30.0, 16.0, 15.0, 22.0, 15.0, 20.0, 14.0, 28.0, 17.0, 24.0, 12.0, 16.0, 20.0],
    'CIBIL_Score':            [620, 780, 580, 810, 720, np.nan, 750, 830, 600, 740, 790, 590, 760, 710, 820, 610, 770, 680, 730, 780],
    'Employment_Type':        ['Salaried', 'Salaried', 'Self-Employed', 'Salaried', 'Self-Employed', 'Self-Employed', 'Salaried', 'Salaried', 'Self-Employed', 'Salaried', 'Salaried', 'Self-Employed', 'Salaried', 'Self-Employed', 'Salaried', 'Salaried', 'Self-Employed', 'Salaried', 'Self-Employed', 'Salaried'],
    'Loan_Approved':          ['No', 'Yes', 'No', 'Yes', 'Yes', 'No', 'Yes', 'Yes', 'No', 'Yes', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes']
}

df = pd.DataFrame(data)
df['CIBIL_Score'] = df['CIBIL_Score'].fillna(df['CIBIL_Score'].median())
df = df.drop_duplicates().reset_index(drop=True)

# 2. Feature Engineering, Encoding & Split
df['Loan_to_Income_Ratio'] = df['Loan_Amount_Lakhs'] / df['Applicant_Income_Lakhs']
df['Loan_Approved'] = df['Loan_Approved'].map({'Yes': 1, 'No': 0})
df_encoded = pd.get_dummies(df, columns=['Employment_Type'], drop_first=True, dtype=int)

X = df_encoded.drop(columns=['Loan_Approved'])
y = df_encoded['Loan_Approved']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# 3. Scale & Train
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# 4. Local folder-laye save panrom
joblib.dump(model, 'loan_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("Success! loan_model.pkl and scaler.pkl files create aayiduchu.")
