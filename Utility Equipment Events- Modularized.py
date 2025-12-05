#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')


# In[2]:


df = pd.read_csv('data/Expanded_TransformersEventData.csv')
df


# In[3]:


# Step 1: Feature Engineering
def create_features(df, lags=4, rolling_window=3):
    df['Resistance'] = np.where(df['Current'] != 0, df['Voltage'] / df['Current'], 0)
    df['Conductance'] = np.where(df['Voltage'] != 0, df['Current'] / df['Voltage'], 0)
    
    df = df.sort_values(by=["Timestamp", "TransformerID"])
    # Convert timestamp to datetime format
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    
    # Extract time-based features
    df["Year"] = df["Timestamp"].dt.year
    df["Month"] = df["Timestamp"].dt.month
    df["Day"] = df["Timestamp"].dt.day
    df["DayOfWeek"] = df["Timestamp"].dt.dayofweek
    
    # Create lag features
    for lag in range(1, lags + 1):
        for col in ["Voltage", "Current", "Power", "Resistance", "Conductance", "Temperature", "LoadPercentage", "OilLevel"]:
            df[f"{col}_lag{lag}"] = df.groupby("TransformerID")[col].shift(lag)

    # Create rolling statistics (mean, std)
    for col in ["Voltage", "Current", "Power", "Resistance", "Conductance", "Temperature", "LoadPercentage", "OilLevel"]:
        df[f"{col}_rolling_mean"] = df.groupby("TransformerID")[col].transform(lambda x: x.rolling(rolling_window).mean())
        df[f"{col}_rolling_std"] = df.groupby("TransformerID")[col].transform(lambda x: x.rolling(rolling_window).std())

    # Drop rows with NaN values due to lagging
    df = df.dropna().reset_index(drop=True)
    
    return df


# In[4]:


# Step 2: Data Preprocessing
def preprocess_data(df):
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split

    label_encoder_event = LabelEncoder()
    df["EventEncoded"] = label_encoder_event.fit_transform(df["Event"])
    
    # Define features and target variable
    features = [col for col in df.columns if "_lag" in col or "_rolling" in col or col in ["Year", "Month", "Day", "DayOfWeek"]]
    target = "EventEncoded"
    
    # Train-test split (time-based)
    train_size = int(len(df) * 0.8)
    X_train, X_test = df[features].iloc[:train_size], df[features].iloc[train_size:]
    y_train, y_test = df[target].iloc[:train_size], df[target].iloc[train_size:]
    
    return X_train, X_test, y_train, y_test, label_encoder_event


# In[5]:


# Step 3: Train XGBoost Model
def train_xgboost_model(X_train, y_train):
    import xgboost as xgb
    xgb_model = xgb.XGBClassifier(objective="multi:softmax", 
                                  num_class=len(np.unique(y_train)), 
                                  eval_metric="mlogloss", 
                                  use_label_encoder=False, 
                                  max_depth=None, 
                                  n_estimators=100, 
                                  learning_rate=0.3, 
                                  subsample=1, 
                                  colsample_bytree=0.9, 
                                  gamma=0, 
                                  min_child_weight=1, 
                                  random_state=42
                                 )

    xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    from sklearn.metrics import accuracy_score
    y_pred = xgb_model.predict(X_test)
    print(f"XGBoost Model Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    
    return xgb_model


# In[37]:


def predict_event(transformer_id, timestamp, df, model, label_encoder_event, lags=4): 
    # Convert timestamp to datetime
    timestamp = pd.to_datetime(timestamp)

    # Extract recent data for this transformer
    recent_data = df[df["TransformerID"] == transformer_id].sort_values(by="Timestamp").tail(lags)

    if recent_data.empty or recent_data.shape[0] < lags:
        return "Insufficient data for prediction"

    # Create feature dictionary with time-based features
    input_features = {
        "Year": timestamp.year,
        "Month": timestamp.month,
        "Day": timestamp.day,
        "DayOfWeek": timestamp.weekday()
    }

    # Add only lag features (not the current values)
    for lag in range(1, lags + 1):
        for col in ["Voltage", "Current", "Power", "Resistance", "Conductance", "Temperature", "LoadPercentage", "OilLevel"]:
            lag_col = f"{col}_lag{lag}"
            if lag_col in df.columns:  # Ensure column exists
                input_features[lag_col] = recent_data.iloc[-lag][col]

    # Add rolling statistics (mean & std)
    for col in ["Voltage", "Current", "Power", "Resistance", "Conductance", "Temperature", "LoadPercentage", "OilLevel"]:
        rolling_mean_col = f"{col}_rolling_mean"
        rolling_std_col = f"{col}_rolling_std"
        if rolling_mean_col in df.columns and rolling_std_col in df.columns:
            input_features[rolling_mean_col] = recent_data[col].rolling(lags).mean().iloc[-1]
            input_features[rolling_std_col] = recent_data[col].rolling(lags).std().iloc[-1]

    # Convert to DataFrame
    input_df = pd.DataFrame([input_features])

    # Ensure input matches training features
    missing_cols = set(model.feature_names_in_) - set(input_df.columns)
#     if missing_cols:
#         print(f"Missing columns during prediction: {missing_cols}")
    for col in missing_cols:
        input_df[col] = df[col].mean()  # Fill missing columns with dataset-wide mean

    # Drop any extra columns not in training data
    input_df = input_df[model.feature_names_in_]

    # Predict event
    predicted_event_encoded = model.predict(input_df)[0]
    predicted_event = label_encoder_event.inverse_transform([predicted_event_encoded])[0]
    
    # SHAP EXPLANATION
    import shap
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)  # SHAP returns (1, 52, num_classes)

    # Extract only the SHAP values for the predicted class
    shap_values_array = shap_values[0, :, predicted_event_encoded]  # Select class dimension correctly

    # Ensure shape consistency
    if shap_values_array.shape[0] != len(input_df.columns):
        raise ValueError(f"SHAP output shape mismatch: Expected {len(input_df.columns)}, got {shap_values_array.shape[0]}")

    # Compute absolute values for normalization
    total_shap_sum = sum(abs(value) for value in shap_values_array)

    # Convert SHAP values to percentage impact
    feature_contributions = sorted(
        [(feature, value, abs(value) / total_shap_sum * 100) for feature, value in zip(input_df.columns, shap_values_array)],
        key=lambda x: abs(x[1]),  # Sort by absolute SHAP value
        reverse=True
    )

    return predicted_event, feature_contributions[:3]


# In[45]:


# Example Usage:
if __name__ == "__main__":
    # Load data
    df = pd.read_csv("data/Expanded_TransformersEventData.csv")

    # Feature Engineering
    df = create_features(df, lags=4, rolling_window=3)

    # Preprocess Data
    X_train, X_test, y_train, y_test, label_encoder_event = preprocess_data(df)

    # Train Model
    model = train_xgboost_model(X_train, y_train)

    # Predict for a transformer
    transformer_id = "TX-0037"
    future_timestamp = "2025-01-26"
    prediction, top_features = predict_event(transformer_id, future_timestamp, df, model, label_encoder_event, 4)
    
    print(f"Predicted Event for Transformer {transformer_id} on {future_timestamp}: {prediction}")
    print ("Most influential factors: ")
    for feature, shap_importance, impact_percentage in top_features: 
        print ("Feature: " + feature + ", Impact: " + str(round(impact_percentage, 2)) + "%.")


# In[ ]:





# In[ ]:





# In[ ]:




