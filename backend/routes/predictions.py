from flask import Blueprint, request, jsonify
import pandas as pd
import os
from models.heart_predictor import HeartPredictor

predictions_bp = Blueprint('predictions_bp', __name__)

# Load the model
model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'heart_predictor_model.joblib')
predictor = HeartPredictor()

# Check if model exists and load it
if os.path.exists(model_path):
    predictor.load_model(model_path)
else:
    print(f"Warning: Model file not found at {model_path}. Predictions will not work until the model is trained.")

@predictions_bp.route('/predict', methods=['POST'])
def predict():
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.get_json()
    
    # Basic validation
    if not data:
        return jsonify({"error": "No data provided"}), 400

    # Convert to DataFrame
    try:
        df = pd.DataFrame(data, index=[0])
        # Ensure columns are in the same order as during training
        # This is a simplification. A more robust solution would save/load column order.
        # Also, ensure only numeric types are passed to the model.
        df = df.select_dtypes(include=['number'])
    except Exception as e:
        return jsonify({"error": f"Error creating DataFrame: {e}"}), 400

    # Make prediction
    try:
        prediction_proba = predictor.predict_proba(df)
        # Return the probability of the positive class (heart failure)
        risk_probability = prediction_proba[0][1]
        return jsonify({'risk_probability': risk_probability})
    except Exception as e:
        return jsonify({"error": f"Error making prediction: {e}"}), 500
