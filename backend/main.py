import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import json
import uvicorn

# Initialize FastAPI app
app = FastAPI(title="NIDS Prediction API")

# --- 1. Load All 7 Artifacts at Startup ---
try:
    model = joblib.load('nids_model.joblib')
    scaler = joblib.load('scaler.joblib')
    
    with open('class_names.json', 'r') as f:
        class_names = json.load(f)
    
    with open('feature_names.json', 'r') as f:
        all_feature_names = json.load(f)
        
    with open('feature_means.json', 'r') as f:
        all_feature_means = json.load(f)
        
    with open('top_10_features.json', 'r') as f:
        top_10_features = json.load(f)
        
    # --- THIS IS THE NEW FILE ---
    with open('dos_hulk_vector.json', 'r') as f:
        dos_hulk_vector = json.load(f) 

    print("--- All 7 artifacts loaded successfully ---")
    print(f"Top 10 features for form: {top_10_features}")

except FileNotFoundError as e:
    print(f"--- ERROR: {e} ---")
    print("One or more .joblib or .json files not found.")
    print("Please make sure all 7 files are in the 'backend' folder.")
    model = None

# Allow CORS for our frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allows all origins
    allow_credentials=True,
    allow_methods=["*"], # Allows all methods
    allow_headers=["*"], # Allows all headers
)

# --- 2. Define Pydantic Models ---
class TrafficFeatures(BaseModel):
    feature_0: float
    feature_1: float
    feature_2: float
    feature_3: float
    feature_4: float
    feature_5: float
    feature_6: float
    feature_7: float
    feature_8: float
    feature_9: float

def create_feature_dict(features: TrafficFeatures):
    feature_dict = {}
    form_features = features.dict()
    for i, key in enumerate(top_10_features):
        feature_dict[key] = form_features[f'feature_{i}']
    return feature_dict

# --- 3. Define API Endpoints ---

@app.get("/")
def read_root():
    return {"message": "NIDS Prediction API is running. POST to /predict"}

@app.get("/get_form_features")
def get_form_features():
    """Returns the Top 10 features and their mean values for the form."""
    form_data = {}
    for feature in top_10_features:
        form_data[feature] = all_feature_means.get(feature, 0.0)
    return {"top_10_features": top_10_features, "default_values": form_data}


@app.post("/predict")
def predict_intrusion(features: TrafficFeatures):
    """
    This endpoint is flawed because the 10 features are outvoted by the 67 mean features.
    It will almost always predict 'BENIGN'.
    """
    if model is None:
        return {"error": "Model not loaded. Check server logs."}

    full_feature_dict = all_feature_means.copy()
    user_features = create_feature_dict(features)
    full_feature_dict.update(user_features)

    df = pd.DataFrame([full_feature_dict])
    df = df[all_feature_names] 
    scaled_features = scaler.transform(df)

    prediction_index = model.predict(scaled_features)[0]
    prediction_name = class_names[prediction_index]
    probabilities = model.predict_proba(scaled_features)[0]
    confidence = probabilities[prediction_index] * 100

    return {
        "prediction": prediction_name,
        "confidence": f"{confidence:.2f}%",
        "is_attack": bool(prediction_name.upper() != "BENIGN")
    }

# --- THIS IS THE NEW ENDPOINT THAT WORKS ---
@app.get("/test_dos_attack")
def test_dos_attack():
    """
    This special endpoint proves the model works.
    It uses a REAL, full 77-feature "DoS Hulk" vector saved from Colab.
    """
    if model is None:
        return {"error": "Model not loaded. Check server logs."}
        
    print("--- Received /test_dos_attack request ---")
    
    # 1. Load the real attack vector from our JSON file
    df_test = pd.DataFrame([dos_hulk_vector])
    
    # 2. Enforce the 77-column order
    df_test = df_test[all_feature_names]
    
    # 3. Scale the raw vector
    scaled_test = scaler.transform(df_test)
    
    # 4. Predict!
    prediction_index = model.predict(scaled_test)[0]
    prediction_name = class_names[prediction_index]
    
    # 5. Get probabilities
    probabilities = model.predict_proba(scaled_test)[0]
    confidence = probabilities[prediction_index] * 100
    
    print(f"Prediction: {prediction_name}, Confidence: {confidence:.2f}%")

    return {
        "message": "This is a test using a real, full 77-feature 'DoS Hulk' vector.",
        "prediction": prediction_name,
        "confidence": f"{confidence:.2f}%",
        "is_attack": bool(prediction_name.upper() != "BENIGN")
    }


if __name__ == "__main__":
    print("Starting Uvicorn server at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)

