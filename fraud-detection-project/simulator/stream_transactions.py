import time
import requests
import pandas as pd

df = pd.read_csv(
    "C:/Users/araru/OneDrive/Desktop/aru uni/fraud-detection-project/data/fraud_detection_dataset.csv",
    encoding="cp1252"
)
for _, row in df.iterrows():
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json={"sequence": row.tolist()}
    )

    print(response.json())

    time.sleep(2)