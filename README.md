# Dynamic Price Prediction Web App

This Streamlit app follows the workflow in your `Dynamic Price Predication.ipynb` notebook:

1. `pd.get_dummies(..., drop_first=True)`
2. `StandardScaler`
3. `RandomForestRegressor`
4. Target column: `Historical_Cost_of_Ride`

## Run on your computer

1. Install Python.
2. Extract this ZIP folder.
3. Open Command Prompt/Terminal in this folder.
4. Run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser.

## How to use

### Train tab
Upload your original historical dataset CSV. It must contain the column `Historical_Cost_of_Ride`. Click **Train Random Forest model**.

### Predict tab
Upload a new CSV containing the same input feature columns as the training CSV. The target column is not required. Click **Predict ride prices**, then download the results.

## Important
- Your original training CSV (`dynamic_pricing.csv`) is not included because it was not attached with the notebook.
- The new CSV must have the same input column names and compatible data types as the training data.
- The model is kept in the current Streamlit session. If the app/server session resets, train it again.
- This app predicts the target used in the notebook: `Historical_Cost_of_Ride`.
