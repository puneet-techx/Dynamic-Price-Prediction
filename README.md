# RidePrice AI — Dynamic Price Prediction

A Streamlit application for predicting ride prices with a pre-trained Random Forest Regressor.

## Features
- Manual single-ride prediction using an input form (no CSV needed).
- Batch predictions by uploading a CSV.
- Download predictions as CSV.
- Pre-trained model loads automatically; visitors do not need to upload historical training data.

## Files
- `app.py` — Streamlit app
- `model_bundle.pkl` — trained Random Forest model, scaler, and feature metadata
- `requirements.txt` — dependencies

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## CSV input columns
`Number_of_Riders`, `Number_of_Drivers`, `Location_Category`, `Customer_Loyalty_Status`, `Number_of_Past_Rides`, `Average_Ratings`, `Time_of_Booking`, `Vehicle_Type`, `Expected_Ride_Duration`

The target column `Historical_Cost_of_Ride` is not required for prediction.

## Model notes
Preprocessing follows the project notebook: `get_dummies(drop_first=True)` and `StandardScaler`, followed by `RandomForestRegressor`. Predictions are estimates based on the historical training data, not guaranteed or live market fares.
