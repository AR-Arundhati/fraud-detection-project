import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv(
    "C:/Users/araru/OneDrive/Desktop/aru uni/fraud-detection-project/data/fraud_detection_dataset.csv",
    encoding="cp1252"
)

categorical_cols = [
    "Merchant",
    "Merchant Category",
    "Location",
    "Device Type",
    "Card Type"
]

encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values(["User ID", "Timestamp"])

sequence_length = 10