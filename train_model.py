import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
import seaborn as sns
import pickle
import joblib

df=pd.read_csv(r"E:\College\code\dataset\Loan_default.csv")
df = df.drop("LoanID", axis=1)
df = pd.get_dummies(df, drop_first=True)
y = df["Default"]
x = df.drop("Default", axis=1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(x)

x_train,x_test,y_train,y_test=train_test_split(X_scaled,y,test_size=0.3, random_state=42)
model = LogisticRegression(max_iter=3000)
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
y_prob = model.predict_proba(x_test)[:,1]
print("Accuracy:", accuracy_score(y_test, y_pred)*100)
print("ROC AUC:", roc_auc_score(y_test, y_prob)*100)

with open ("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open ("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
joblib.dump(x.columns.tolist(), "feature_columns.pkl")

def emi_rate(p, annual_rate,time):
    monthly_rate=annual_rate/12
    emi = (p * monthly_rate * (1 + monthly_rate)**time) / \
        ((1 + monthly_rate)**time - 1)
    return emi
