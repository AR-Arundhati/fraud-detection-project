from fastapi import FastAPI
import torch
from model.transformer import FraudTransformer

app = FastAPI()

INPUT_DIM = 6

model = FraudTransformer(input_dim=INPUT_DIM)
model.load_state_dict(torch.load("model/saved_model.pth"))
model.eval()


@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}


@app.post("/predict")
def predict(transaction: dict):
    try:
        sequence = transaction["sequence"]


        x = torch.tensor(sequence).float()

        if len(x.shape) == 2:
            x = x.unsqueeze(1)

        with torch.no_grad():
            pred = model(x)

        return {
            "fraud_probability": float(pred.item())
        }

    except Exception as e:
        return {
            "error": str(e)
        }