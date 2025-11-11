from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import json
import numpy as np

# --- 1. Model and Feature Initialization ---
MODEL_PATH = 'ensemble_model.joblib'
SCALER_PATH = 'scaler.joblib'
FEATURES_PATH = 'model_features.json'

model = None
scaler = None
feature_data = None
FEATURE_COLUMNS = []
NUMERICAL_COLS = []
CATEGORICAL_COLS = []

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(FEATURES_PATH, 'r') as f:
        feature_data = json.load(f)
    
    FEATURE_COLUMNS = feature_data['features'] 
    NUMERICAL_COLS = feature_data['numerical_cols']
    CATEGORICAL_COLS = feature_data['categorical_cols']
    
    print("Models and features loaded successfully.")
    
except FileNotFoundError as e:
    print(f"ERROR: Required file not found. Please run train_model.py first. Missing file: {e.filename}")
    FEATURE_COLUMNS = ['age', 'sex', 'trestbps', 'chol', 'fbs', 'thalach', 'exang', 'oldpeak', 'cp_0', 'cp_1', 'cp_2', 'cp_3']
    NUMERICAL_COLS = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    CATEGORICAL_COLS = ['cp']
except Exception as e:
    print(f"An unexpected error occurred during loading: {e}")
    
# --- 2. Input Data Schema (Pydantic Model) ---
class HeartData(BaseModel):
    age: int = Field(..., description="Age in years (29-78)", ge=20, le=100)
    sex: int = Field(..., description="Sex (1=Male, 0=Female)", ge=0, le=1)
    cp: int = Field(..., description="Chest Pain Type (0=Typical Angina, 1=Atypical, 2=Non-Anginal, 3=Asymptomatic)", ge=0, le=3)
    trestbps: float = Field(..., description="Resting Blood Pressure (mm Hg)", ge=90, le=200)
    chol: float = Field(..., description="Serum Cholesterol (mg/dl)", ge=100, le=600)
    fbs: int = Field(..., description="Fasting Blood Sugar > 120 mg/dl (1=True, 0=False)", ge=0, le=1)
    thalach: float = Field(..., description="Maximum Heart Rate Achieved", ge=70, le=220)
    exang: int = Field(..., description="Exercise Induced Angina (1=Yes, 0=No)", ge=0, le=1)
    oldpeak: float = Field(..., description="ST depression induced by exercise relative to rest", ge=0.0, le=6.2)

# --- 3. Preprocessing Function for API Input ---
def preprocess_input(data: dict) -> pd.DataFrame:
    """
    Converts raw API input dictionary into a scaled, encoded DataFrame
    ready for the ML model.
    """
    input_df = pd.DataFrame([data])
    
    # 3a. One-Hot Encoding for categorical features (cp)
    input_encoded = pd.get_dummies(input_df, columns=CATEGORICAL_COLS)
    
    # 3b. Align columns to match the training data feature order (CRUCIAL)
    final_input_df = input_encoded.reindex(columns=FEATURE_COLUMNS, fill_value=0)
    
    # 3c. Standard Scaling for numerical features
    final_input_df[NUMERICAL_COLS] = scaler.transform(final_input_df[NUMERICAL_COLS])
    
    return final_input_df.astype(float)


# --- 4. FastAPI Application Setup ---
app = FastAPI(
    title="CardioCheck API",
    description="Heart Disease Risk Prediction using an Ensemble Model."
)

origins = ["*"] 

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 5. API Endpoints ---

@app.get("/")
def read_root():
    """Health check endpoint."""
    return {"message": "CardioCheck API is running."}

@app.post("/predict")
def predict_risk(data: HeartData):
    """
    Predicts the risk of heart disease based on input health metrics.
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model or Scaler not loaded. Please ensure train_model.py was executed successfully.")

    try:
        # Run preprocessing on the raw input
        processed_input = preprocess_input(data.model_dump())

        # Prediction
        prediction_proba = model.predict_proba(processed_input)[0][1]
        prediction_class = int(model.predict(processed_input)[0])
        
        # Format results
        risk_label = "High Risk" if prediction_class == 1 else "Low Risk"
        probability_percent = round(prediction_proba * 100, 2)
        
        return {
            "prediction_class": prediction_class,
            "risk_label": risk_label,
            "probability": probability_percent,
            "message": "Prediction calculated successfully."
        }

    except Exception as e:
        print(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Internal prediction error: {e}")