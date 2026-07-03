import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load Dataset
df = pd.read_csv("Lung Cancer.csv")

# Remove unnecessary columns
df = df.drop(["id", "diagnosis_date", "end_treatment_date"], axis=1)

# Encode categorical columns
label_encoders = {}

categorical_columns = [
    "gender",
    "country",
    "cancer_stage",
    "family_history",
    "smoking_status",
    "hypertension",
    "asthma",
    "cirrhosis",
    "other_cancer",
    "treatment_type"
]

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Features and Target
X = df.drop("survived", axis=1)
y = df["survived"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Save Model
joblib.dump(model, "model.pkl")

# Save Encoders
joblib.dump(label_encoders, "encoders.pkl")

print("Model Trained Successfully!")