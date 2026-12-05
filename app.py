import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Dynamic Price Prediction", page_icon="🚕", layout="wide")
st.title("🚕 Dynamic Price Prediction")
st.write("Upload new ride records and get estimated ride prices using a pre-trained Random Forest model.")

@st.cache_resource
def load_bundle():
    with open("model_bundle.pkl", "rb") as f:
        return pickle.load(f)

try:
    bundle = load_bundle()
except Exception as e:
    st.error("The trained model could not be loaded. Please ensure model_bundle.pkl is uploaded in the GitHub repository.")
    st.stop()

uploaded = st.file_uploader("Upload new ride data (CSV)", type=["csv"])
if uploaded is not None:
    try:
        data = pd.read_csv(uploaded)
        original_data = data.copy()
        st.subheader("Uploaded data preview")
        st.dataframe(data.head(10), use_container_width=True)

        target = bundle["target"]
        if target in data.columns:
            data = data.drop(columns=[target])

        required = bundle["input_columns"]
        missing = [col for col in required if col not in data.columns]
        if missing:
            st.error("Missing required columns: " + ", ".join(missing))
            st.stop()

        extra = [col for col in data.columns if col not in required]
        data = data[required].copy()
        encoded = pd.get_dummies(data, drop_first=True)
        encoded = encoded.reindex(columns=bundle["feature_columns"], fill_value=0)
        scaled = bundle["scaler"].transform(encoded)
        predictions = bundle["model"].predict(scaled)

        results = original_data.copy()
        results["Predicted_Historical_Cost_of_Ride"] = predictions
        st.success(f"Predictions generated for {len(results)} ride records.")
        st.subheader("Prediction results")
        st.dataframe(results, use_container_width=True)
        st.download_button(
            "⬇️ Download predictions CSV",
            results.to_csv(index=False).encode("utf-8"),
            "dynamic_price_predictions.csv",
            "text/csv"
        )
        if extra:
            st.info("Extra columns were ignored: " + ", ".join(extra))
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.caption("Model trained on the project's historical ride dataset. Predictions are estimates, not guaranteed prices.")
