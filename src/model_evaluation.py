import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

df = pd.read_csv("../data/cars_featured.csv")

model = joblib.load("../models/car_price_model.joblib")

X = df.drop("priceusd", axis=1)
y = df["priceusd"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print(f"MAE : {mae:.2f}")
print(f"MSE : {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R²  : {r2:.4f}")

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": predictions
})

results["Error"] = abs(
    results["Actual Price"] -
    results["Predicted Price"]
)

print(results.head(10))