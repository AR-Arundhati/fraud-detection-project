import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from transformer import FraudTransformer

# Load dataset (real header starts on row 2)
df = pd.read_csv(
    "data/fraud_detection_dataset.csv",
    encoding="cp1252",
    header=1
)

# Clean column names
df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace(" ", "_")

print("Dataset Columns:")
print(df.columns)

# Encode categorical columns
categorical_cols = [
    "Merchant",
    "Merchant_Category",
    "Location",
    "Device_Type",
    "Card_Type"
]

for col in categorical_cols:
    df[col] = df[col].astype("category").cat.codes

# Convert target
df["Is_Fraud"] = df["Is_Fraud"].map({
    "FRAUD": 1,
    "LEGIT": 0
})

# Drop non-useful columns
drop_cols = [
    "Transaction_ID",
    "User_ID",
    "Timestamp",
    "Is_Fraud"
]

X = df.drop(columns=drop_cols)

# Keep numeric only
X = X.select_dtypes(include=["int64", "float64"])

y = df["Is_Fraud"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert to tensors
X_train = torch.tensor(X_train.values).float()
y_train = torch.tensor(y_train.values).float().unsqueeze(1)

# Add sequence dimension
X_train = X_train.unsqueeze(1)

# Model
model = FraudTransformer(input_dim=X_train.shape[2])

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train
for epoch in range(20):
    optimizer.zero_grad()

    outputs = model(X_train)

    loss = criterion(outputs, y_train)

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item()}")

# Save model
torch.save(model.state_dict(), "model/saved_model.pth")

print("Model saved successfully!")