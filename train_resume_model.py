import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
df = pd.read_csv("synthetic_resume_dataset_10000.csv")

print("Dataset Loaded Successfully")
print(df.head())

le_job = LabelEncoder()
le_degree = LabelEncoder()

df["job_title"] = le_job.fit_transform(df["job_title"])
df["degree"] = le_degree.fit_transform(df["degree"])

X = df.drop(["candidate_id", "shortlisted"], axis=1)
y = df["shortlisted"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled, y_train)

log_preds = log_model.predict(X_test_scaled)

print("\n===== Logistic Regression =====")
print("Accuracy:", accuracy_score(y_test, log_preds))
print(classification_report(y_test, log_preds))

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_preds = rf_model.predict(X_test)

print("\n===== Random Forest =====")
print("Accuracy:", accuracy_score(y_test, rf_preds))
print(classification_report(y_test, rf_preds))

importance = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\n===== Feature Importance =====")
print(importance)

joblib.dump(rf_model, "resume_shortlist_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le_job, "job_encoder.pkl")
joblib.dump(le_degree, "degree_encoder.pkl")

print("\nModel Saved Successfully!")