import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

TARGET = "Historical_Cost_of_Ride"

st.set_page_config(page_title="Dynamic Price Prediction", page_icon="🚕", layout="wide")
st.title("🚕 Dynamic Price Prediction")
st.write("Upload historical ride data to train the model, then upload new ride data to predict ride prices.")

def prepare_training_data(df):
    if TARGET not in df.columns:
        raise ValueError(f"Training CSV must contain the target column: {TARGET}")
    if df.empty:
        raise ValueError("The uploaded training CSV is empty.")
    y = pd.to_numeric(df[TARGET], errors="coerce")
    valid = y.notna()
    x = df.loc[valid].drop(columns=[TARGET]).copy()
    y = y.loc[valid]
    if x.empty or len(x) < 5:
        raise ValueError("Please upload at least 5 valid training rows.")
    # Match the notebook preprocessing: one-hot encoding, drop_first=True, then StandardScaler.
    x_encoded = pd.get_dummies(x, drop_first=True)
    return x, x_encoded, y

if "trained_model" not in st.session_state:
    st.session_state.trained_model = None
    st.session_state.scaler = None
    st.session_state.feature_columns = None
    st.session_state.input_columns = None
    st.session_state.metrics = None

tab_train, tab_predict = st.tabs(["1. Train model", "2. Predict new data"])

with tab_train:
    st.subheader("Train using historical data")
    st.caption(f"Your training CSV must contain the target column: `{TARGET}`")
    train_file = st.file_uploader("Upload historical training CSV", type=["csv"], key="train_csv")
    if train_file is not None:
        try:
            train_df = pd.read_csv(train_file)
            st.write("Training data preview")
            st.dataframe(train_df.head(10), use_container_width=True)
            st.write(f"Rows: {len(train_df):,}  |  Columns: {len(train_df.columns)}")
            if st.button("Train Random Forest model", type="primary"):
                raw_x, x_encoded, y = prepare_training_data(train_df)
                scaler = StandardScaler()
                x_scaled = scaler.fit_transform(x_encoded)
                x_train, x_test, y_train, y_test = train_test_split(
                    x_scaled, y, test_size=0.2, random_state=101
                )
                model = RandomForestRegressor(random_state=42)
                model.fit(x_train, y_train)
                predictions = model.predict(x_test)
                mse = mean_squared_error(y_test, predictions)
                try:
                    mape = 100 * mean_absolute_percentage_error(y_test, predictions)
                except Exception:
                    mape = float("nan")
                st.session_state.trained_model = model
                st.session_state.scaler = scaler
                st.session_state.feature_columns = list(x_encoded.columns)
                st.session_state.input_columns = list(raw_x.columns)
                st.session_state.metrics = {"mse": mse, "mape": mape}
                st.success("Model trained successfully. Open the Predict new data tab.")
        except Exception as e:
            st.error(f"Could not train the model: {e}")

    if st.session_state.trained_model is not None:
        st.success("A trained model is ready in this session.")
        metrics = st.session_state.metrics
        c1, c2 = st.columns(2)
        c1.metric("Mean Squared Error (MSE)", f"{metrics['mse']:,.2f}")
        c2.metric("MAPE", "N/A" if np.isnan(metrics["mape"]) else f"{metrics['mape']:.2f}%")

with tab_predict:
    st.subheader("Upload new ride records")
    if st.session_state.trained_model is None:
        st.info("First train the model in the Train model tab using a CSV with Historical_Cost_of_Ride.")
    else:
        st.caption("Upload a CSV with the same input columns used in the training dataset. The target column is not required.")
        prediction_file = st.file_uploader("Upload new/unseen ride data CSV", type=["csv"], key="predict_csv")
        if prediction_file is not None:
            try:
                new_df = pd.read_csv(prediction_file)
                st.write("Uploaded data preview")
                st.dataframe(new_df.head(10), use_container_width=True)

                if TARGET in new_df.columns:
                    new_df = new_df.drop(columns=[TARGET])

                required = st.session_state.input_columns
                missing = [c for c in required if c not in new_df.columns]
                extra = [c for c in new_df.columns if c not in required]
                if missing:
                    st.error("Missing required columns: " + ", ".join(missing))
                else:
                    # Keep the training column order; ignore extra columns.
                    new_df = new_df[required].copy()
                    encoded = pd.get_dummies(new_df, drop_first=True)
                    encoded = encoded.reindex(columns=st.session_state.feature_columns, fill_value=0)
                    scaled = st.session_state.scaler.transform(encoded)
                    if st.button("Predict ride prices", type="primary"):
                        predicted = st.session_state.trained_model.predict(scaled)
                        result = pd.read_csv(prediction_file)
                        result["Predicted_Historical_Cost_of_Ride"] = predicted
                        st.success(f"Prediction completed for {len(result):,} rows.")
                        st.dataframe(result, use_container_width=True)
                        csv = result.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "⬇️ Download predictions CSV",
                            data=csv,
                            file_name="dynamic_price_predictions.csv",
                            mime="text/csv"
                        )
                        if extra:
                            st.caption("Extra columns were ignored: " + ", ".join(extra))
            except Exception as e:
                st.error(f"Prediction failed: {e}")

st.divider()
st.caption("Model approach follows your notebook: pandas get_dummies(drop_first=True) → StandardScaler → RandomForestRegressor. "
           "Predictions are estimates from the uploaded historical training data.")
