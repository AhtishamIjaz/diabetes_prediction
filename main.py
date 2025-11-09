import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

DATA_PATH = os.path.join("data", "diabetes.csv")
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "diabetes_model.pkl")

cols = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]

df = pd.read_csv(DATA_PATH, names=cols)

# Replace zeros in certain columns with median (treat as missing)
zero_cols = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
for c in zero_cols:
    med = df.loc[df[c] != 0, c].median()
    df.loc[df[c] == 0, c] = med

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(model, MODEL_PATH)
print(f"Saved model to: {MODEL_PATH}")

# sample prediction
sample = [[2, 120, 70, 30, 100, 25.0, 0.5, 33]]
print("Sample prediction (0=No,1=Yes):", int(model.predict(sample)[0]))
