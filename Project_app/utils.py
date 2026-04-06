import json
import pickle
import numpy as np
import config

class HomeInsurancePrediction:
    def __init__(self, **kwargs):
        # store raw input payload
        self.input_data = kwargs   

    def load_model_and_json(self):
        with open(config.MODEL_FILE_PATH, "rb") as f:
            self.model = pickle.load(f)
        with open(config.JSON_FILE_PATH, "r") as f:
            self.project_data = json.load(f)

    def predict_ins(self):
        self.load_model_and_json()
        columns = self.project_data["columns"]

        # Arrange input features in correct order
        arr = [self.input_data.get(col, 0) for col in columns]
        X = np.array([arr])

        # Prediction
        pred = self.model.predict(X)[0]
        prob = None
        if hasattr(self.model, "predict_proba"):
            prob = self.model.predict_proba(X)[0, 1]

        return {
            "prediction": str(pred), 
            "probability": float(prob) if prob is not None else None
        }
