import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
model = joblib.load("model.joblib")

class MachineInput(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: MachineInput):
    features_df = pd.DataFrame(
        [
            {
                "air_temp_k": data.air_temp_k,
                "process_temp_k": data.process_temp_k,
                "rotational_speed_rpm": data.rotational_speed_rpm,
                "torque_nm": data.torque_nm,
                "tool_wear_min": data.tool_wear_min,
            }
        ]
    )
    prediction = int(model.predict(features_df)[0])
    probability = float(model.predict_proba(features_df)[0, 1])
    return {
        "prediction": prediction,
        "probability_of_failure": round(probability, 4),
    }
