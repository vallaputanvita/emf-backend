from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os
import numpy as np
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, "..", "models", "rf_model.joblib")
SCALER_PATH  = os.path.join(BASE_DIR, "..", "models", "scaler.joblib")
ENCODER_PATH = os.path.join(BASE_DIR, "..", "models", "label_encoder.joblib")

app = Flask(__name__)
CORS(app)

# Load once at startup
model  = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
le     = joblib.load(ENCODER_PATH)

# In-memory prediction log (last 50)
prediction_log = []

from flask import send_file

@app.route("/dashboard")
def dashboard():
    return send_file(os.path.join(BASE_DIR, "index.html"))

@app.route("/")
def index():
    return send_file(os.path.join(BASE_DIR, "..", "frontend", "index.html"))

@app.route("/health")
def health():
    return jsonify({"status": "online"})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    required = ["EMF_mG", "AQI", "Temperature_C", "Humidity_%", "Oxygen_Level"]

    if not data:
        return jsonify({"error": "No JSON payload provided"}), 400
    if any(k not in data for k in required):
        return jsonify({"error": f"Required fields: {required}"}), 400

    try:
        features = np.array([[
            float(data["EMF_mG"]),
            float(data["AQI"]),
            float(data["Temperature_C"]),
            float(data["Humidity_%"]),
            float(data["Oxygen_Level"])
        ]])

        features_scaled = scaler.transform(features)
        pred_idx = model.predict(features_scaled)[0]
        label = le.inverse_transform([pred_idx])[0]

        proba = {}
        if hasattr(model, "predict_proba"):
            proba_arr = model.predict_proba(features_scaled)[0]
            proba = dict(zip(le.classes_, [round(float(p), 4) for p in proba_arr]))

        # Risk score 0-100
        risk_score = int(proba.get("High", 0) * 100)

        advisories = {
            "Low":      "Environment is safe. No action needed.",
            "Moderate": "Caution advised. Limit prolonged exposure and monitor readings.",
            "High":     "⚠️ HIGH RISK! Evacuate or ventilate the area immediately."
        }

        result = {
            "prediction":    label,
            "risk_score":    risk_score,
            "probabilities": proba,
            "advisory":      advisories[label],
            "timestamp":     datetime.now().isoformat(),
            "inputs":        {k: data[k] for k in required}
        }

        prediction_log.append(result)
        if len(prediction_log) > 50:
            prediction_log.pop(0)

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/history")
def history():
    return jsonify({"count": len(prediction_log), "records": list(reversed(prediction_log))})

if __name__ == "__main__":
    print("[✓] EMF-Oxygen Risk API starting...")
    app.run()
