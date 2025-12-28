# ===============================
# CUSTOMER CHURN PREDICTION MODEL
# ===============================

# 1️⃣ Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

# 2️⃣ Load Dataset
df = pd.read_csv("telco communication.csv")
print("Dataset Loaded:")
print(df.head())

# 3️⃣ Data Cleaning
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
df.drop('customerID', axis=1, inplace=True)

# 4️⃣ Encode Categorical Variables
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

# 5️⃣ Split Features & Target
X = df.drop('Churn', axis=1)
y = df['Churn']

# 6️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7️⃣ Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 8️⃣ Logistic Regression
lr = LogisticRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("\n--- Logistic Regression ---")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

# 9️⃣ Random Forest Classifier
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\n--- Random Forest ---")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# 10️⃣ Confusion Matrix for Random Forest
cm = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Random Forest")
plt.show()

# 11️⃣ ROC-AUC Score
y_prob = rf.predict_proba(X_test)[:,1]
roc_score = roc_auc_score(y_test, y_prob)
print("\nROC-AUC Score (Random Forest):", roc_score)

# 12️⃣ Predict a New Customer
# Example new customer data (numeric encoded & scaled)
# Make sure order matches X columns: [gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, MonthlyCharges, TotalCharges]
new_customer = np.array([[1, 0, 1, 0, 12, 1, 0, 1, 0, 1, 70, 840]])
new_customer_scaled = scaler.transform(new_customer)
prediction = rf.predict(new_customer_scaled)

if prediction[0] == 1:
    print("\nNew Customer Prediction: LIKELY TO CHURN")
else:
    print("\nNew Customer Prediction: WILL STAY")
