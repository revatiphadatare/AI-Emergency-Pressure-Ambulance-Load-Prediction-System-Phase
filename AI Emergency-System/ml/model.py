import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

class AmbulanceLoadModel:
    def __init__(self):
        self.model = LinearRegression()
        self.trained = False

    def train(self, path):
        df = pd.read_csv(path)

        self.city_data = df
        X = df[['hour', 'emergency_calls']]
        y = df['ambulances_available']

        self.model.fit(X, y)
        self.trained = True

    def predict(self, city, hour, calls):
        if not self.trained:
            raise RuntimeError("Model not trained")

        # City filter (scalability)
        city_df = self.city_data[self.city_data['city'] == city]
        if city_df.empty:
            raise ValueError("City not found")

        X = np.array([[hour, calls]])
        prediction = float(self.model.predict(X)[0])

        if prediction < 10:
            pressure = "HIGH"
        elif prediction < 20:
            pressure = "MEDIUM"
        else:
            pressure = "LOW"

        return round(prediction, 2), pressure
