from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ml")))

from model import AmbulanceLoadModel

app = FastAPI(title="AI Emergency Pressure System")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = AmbulanceLoadModel()
model.train("data/emergency_data.csv")

ALERT_THRESHOLD = 15

@app.get("/")
def root():
    return {"status": "API running successfully"}

@app.get("/predict")
def predict(
    city: str = Query(...),
    hour: int = Query(..., ge=0, le=23),
    emergency_calls: int = Query(..., ge=0)
):
    predicted, pressure = model.predict(city, hour, emergency_calls)
    alert = predicted <= ALERT_THRESHOLD

    return {
        "city": city,
        "hour": hour,
        "emergency_calls": emergency_calls,
        "predicted_ambulances": predicted,
        "pressure_level": pressure,
        "alert_triggered": alert
    }
