# Dynamic Price Prediction

A Streamlit web app that predicts ride prices from a new CSV using a pre-trained Random Forest Regressor.

## Files
- `app.py` — Streamlit prediction interface
- `model_bundle.pkl` — trained model, scaler, and feature-column metadata
- `requirements.txt` — Python dependencies

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Use the app
1. Open the app.
2. Upload a new ride-data CSV.
3. The app predicts `Historical_Cost_of_Ride`.
4. Download the results as a CSV.

The uploaded CSV must contain these input columns:
- `Number_of_Riders`
- `Number_of_Drivers`
- `Location_Category`
- `Customer_Loyalty_Status`
- `Number_of_Past_Rides`
- `Average_Ratings`
- `Time_of_Booking`
- `Vehicle_Type`
- `Expected_Ride_Duration`

The target column `Historical_Cost_of_Ride` is not required in a new prediction file.

## Model
- Preprocessing: `pandas.get_dummies(drop_first=True)` and `StandardScaler`
- Estimator: `RandomForestRegressor(random_state=42)`
- Training dataset: 1,000 rows
- Holdout test metrics (20% split, random_state=101):
  - MAE: 52.36
  - RMSE: 70.74
  - R²: 0.8688

## Important
The model is already trained and stored in `model_bundle.pkl`. App visitors do not need to upload the historical training dataset or train the model again. Keep `app.py` and `model_bundle.pkl` in the same GitHub repository root.
