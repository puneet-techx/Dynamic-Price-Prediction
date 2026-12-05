import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="RidePrice AI | Dynamic Price Prediction", page_icon="🚕", layout="wide")

@st.cache_resource
def load_bundle():
    with open("model_bundle.pkl", "rb") as f:
        return pickle.load(f)

st.title("🚕 RidePrice AI")
st.caption("AI-powered Dynamic Ride Price Prediction")
try:
    bundle = load_bundle()
except Exception:
    st.error("Trained model could not be loaded. Make sure model_bundle.pkl is in the same GitHub repository folder as app.py.")
    st.stop()

st.success("Pre-trained Random Forest model is ready")

def prepare_features(frame):
    encoded = pd.get_dummies(frame, drop_first=True)
    encoded = encoded.reindex(columns=bundle["feature_columns"], fill_value=0)
    return bundle["scaler"].transform(encoded)

manual_tab, csv_tab, about_tab = st.tabs(["📝 Manual Prediction", "📂 CSV Batch Prediction", "ℹ️ About Model"])

with manual_tab:
    st.subheader("Predict price for one ride")
    st.write("Enter the ride details below. No CSV upload is needed.")
    with st.form("manual_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            riders = st.number_input("Number of Riders", min_value=0, max_value=100000, value=45, step=1)
            drivers = st.number_input("Number of Drivers", min_value=0, max_value=100000, value=30, step=1)
            location = st.selectbox("Location Category", ["Urban", "Suburban", "Rural"])
        with c2:
            loyalty = st.selectbox("Customer Loyalty Status", ["Regular", "Silver", "Gold"])
            past_rides = st.number_input("Number of Past Rides", min_value=0, max_value=1000000, value=25, step=1)
            rating = st.number_input("Average Ratings", min_value=0.0, max_value=5.0, value=4.5, step=0.1)
        with c3:
            booking_time = st.selectbox("Time of Booking", ["Morning", "Afternoon", "Evening", "Night"])
            vehicle = st.selectbox("Vehicle Type", ["Economy", "Premium"])
            duration = st.number_input("Expected Ride Duration (minutes)", min_value=1, max_value=10000, value=45, step=1)
        submitted = st.form_submit_button("✨ Predict Ride Price", type="primary", use_container_width=True)

    if submitted:
        manual_data = pd.DataFrame([{
            "Number_of_Riders": riders,
            "Number_of_Drivers": drivers,
            "Location_Category": location,
            "Customer_Loyalty_Status": loyalty,
            "Number_of_Past_Rides": past_rides,
            "Average_Ratings": rating,
            "Time_of_Booking": booking_time,
            "Vehicle_Type": vehicle,
            "Expected_Ride_Duration": duration
        }])
        try:
            scaled = prepare_features(manual_data)
            price = float(bundle["model"].predict(scaled)[0])
            st.divider()
            st.subheader("Predicted ride price")
            st.metric("Estimated price", f"₹{price:,.2f}")
            st.caption("This is a model estimate based on the historical training data, not a guaranteed fare.")
            result = manual_data.copy()
            result["Predicted_Historical_Cost_of_Ride"] = price
            st.download_button("⬇️ Download this prediction (CSV)",
                               result.to_csv(index=False).encode("utf-8"),
                               "single_ride_prediction.csv", "text/csv")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

with csv_tab:
    st.subheader("Predict prices for multiple rides")
    st.write("Upload a CSV containing the same nine input columns used to train the model.")
    uploaded = st.file_uploader("Upload new ride data (CSV)", type=["csv"], key="batch_csv")
    if uploaded is not None:
        try:
            original_data = pd.read_csv(uploaded)
            st.write("Uploaded data preview")
            st.dataframe(original_data.head(10), use_container_width=True)
            prediction_data = original_data.drop(columns=[bundle["target"]], errors="ignore")
            required = bundle["input_columns"]
            missing = [col for col in required if col not in prediction_data.columns]
            extra = [col for col in prediction_data.columns if col not in required]
            if missing:
                st.error("Missing required columns: " + ", ".join(missing))
            else:
                prediction_data = prediction_data[required].copy()
                if st.button("✨ Predict prices for all rows", type="primary"):
                    scaled = prepare_features(prediction_data)
                    predictions = bundle["model"].predict(scaled)
                    results = original_data.copy()
                    results["Predicted_Historical_Cost_of_Ride"] = predictions
                    st.success(f"Predictions generated for {len(results):,} rides.")
                    st.dataframe(results, use_container_width=True)
                    st.download_button("⬇️ Download prediction results (CSV)",
                                       results.to_csv(index=False).encode("utf-8"),
                                       "dynamic_price_predictions.csv", "text/csv")
                    if extra:
                        st.info("Extra columns were ignored: " + ", ".join(extra))
        except Exception as e:
            st.error(f"Could not process this CSV: {e}")

with about_tab:
    st.subheader("About this machine learning model")
    st.write("This app uses a pre-trained Random Forest Regressor. Visitors do not need to upload historical training data.")
    st.markdown("""
    **Workflow**
    1. Categorical columns are one-hot encoded with `pandas.get_dummies(drop_first=True)`.
    2. Features are transformed using the saved `StandardScaler`.
    3. The saved `RandomForestRegressor` predicts `Historical_Cost_of_Ride`.

    **Input columns required for CSV prediction**
    - `Number_of_Riders`
    - `Number_of_Drivers`
    - `Location_Category`
    - `Customer_Loyalty_Status`
    - `Number_of_Past_Rides`
    - `Average_Ratings`
    - `Time_of_Booking`
    - `Vehicle_Type`
    - `Expected_Ride_Duration`
    """)
    st.info("Predictions are estimates learned from the supplied historical dataset. They are not live market prices or guaranteed fares.")

st.divider()
st.caption("RidePrice AI • Dynamic Price Prediction • Random Forest Regressor")
