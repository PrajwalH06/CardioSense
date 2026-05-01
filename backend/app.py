from flask import Flask, jsonify, request, render_template, send_from_directory
from flask_cors import CORS
import numpy as np
import neurokit2 as nk
import os
from clinical_model import ClinicalHeartPredictor

# Resolve paths to the frontend directory
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), '..', 'frontend')
TEMPLATE_DIR = os.path.join(FRONTEND_DIR, 'templates')
STATIC_DIR = os.path.join(FRONTEND_DIR, 'static')

app = Flask(__name__, template_folder=TEMPLATE_DIR, static_folder=STATIC_DIR)
CORS(app) # Enable CORS for all routes

# Initialize the predictor
predictor = ClinicalHeartPredictor()
model_path = os.path.join(os.path.dirname(__file__), 'models', 'clinical_heart_predictor.joblib')

# Try to load pre-trained model
if os.path.exists(model_path):
    predictor.load_model(model_path)
    print("Pre-trained model loaded successfully")
else:
    print("No pre-trained model found. Please train the model first.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/status')
def api_status():
    return jsonify({
        "message": "CardioSense Backend is running!",
        "version": "2.0.0",
        "model_loaded": predictor.is_trained
    })

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_status": "loaded" if predictor.is_trained else "not_loaded"
    })

@app.route('/predict', methods=['POST'])
def predict_heart_attack():
    """Predict heart attack risk from clinical features"""
    try:
        if not predictor.is_trained:
            return jsonify({
                "error": "Model not trained. Please train the model first."
            }), 400
        
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        # Extract features from request
        features = data.get('features', {})
        if not features:
            return jsonify({"error": "No features provided"}), 400
        
        # Make prediction
        prediction = predictor.predict(features)
        
        return jsonify({
            "success": True,
            "prediction": prediction,
            "input_features": features
        })
        
    except Exception as e:
        return jsonify({
            "error": f"Prediction failed: {str(e)}"
        }), 500

@app.route('/process_ecg', methods=['POST'])
def process_ecg():
    """Process ECG signal and extract features"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        ecg_signal = data.get('ecg_signal', [])
        sampling_rate = data.get('sampling_rate', 125)
        
        if not ecg_signal:
            return jsonify({"error": "No ECG signal provided"}), 400
        
        # Convert to numpy array
        ecg_signal = np.array(ecg_signal)
        
        # Process ECG signal
        _, r_peaks = nk.ecg_peaks(ecg_signal, sampling_rate=sampling_rate)
        hrv_features = nk.hrv(r_peaks, sampling_rate=sampling_rate, show=False)
        
        # Convert to dictionary
        features = hrv_features.to_dict('records')[0]
        
        # Clean features (remove NaN values)
        cleaned_features = {k: v for k, v in features.items() if not np.isnan(v)}
        
        return jsonify({
            "success": True,
            "ecg_features": cleaned_features,
            "processing_info": {
                "signal_length": len(ecg_signal),
                "sampling_rate": sampling_rate,
                "num_features": len(cleaned_features)
            }
        })
        
    except Exception as e:
        return jsonify({
            "error": f"ECG processing failed: {str(e)}"
        }), 500

@app.route('/predict_from_ecg', methods=['POST'])
def predict_from_ecg():
    """Process ECG signal and predict heart attack risk"""
    try:
        if not predictor.is_trained:
            return jsonify({
                "error": "Model not trained. Please train the model first."
            }), 400
        
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        ecg_signal = data.get('ecg_signal', [])
        clinical_features = data.get('clinical_features', {})
        sampling_rate = data.get('sampling_rate', 125)
        
        if not ecg_signal:
            return jsonify({"error": "No ECG signal provided"}), 400
        
        # Convert to numpy array
        ecg_signal = np.array(ecg_signal)
        
        # Process ECG signal
        _, r_peaks = nk.ecg_peaks(ecg_signal, sampling_rate=sampling_rate)
        hrv_features = nk.hrv(r_peaks, sampling_rate=sampling_rate, show=False)
        
        # Convert to dictionary and clean
        ecg_features = hrv_features.to_dict('records')[0]
        ecg_features = {k: v for k, v in ecg_features.items() if not np.isnan(v)}
        
        # Combine ECG features with clinical features
        all_features = {**ecg_features, **clinical_features}
        
        # Make prediction
        prediction = predictor.predict(all_features)
        
        return jsonify({
            "success": True,
            "prediction": prediction,
            "ecg_features": ecg_features,
            "clinical_features": clinical_features,
            "processing_info": {
                "signal_length": len(ecg_signal),
                "sampling_rate": sampling_rate,
                "total_features": len(all_features)
            }
        })
        
    except Exception as e:
        return jsonify({
            "error": f"ECG prediction failed: {str(e)}"
        }), 500

@app.route('/model_info')
def model_info():
    """Get information about the loaded model"""
    try:
        if not predictor.is_trained:
            return jsonify({
                "model_loaded": False,
                "message": "No model loaded"
            })
        
        feature_importance = predictor.get_feature_importance()[:10]  # Top 10
        
        return jsonify({
            "model_loaded": True,
            "feature_count": len(predictor.feature_names),
            "feature_names": predictor.feature_names,
            "top_features": [
                {"feature": feat, "importance": float(imp)} 
                for feat, imp in feature_importance
            ]
        })
        
    except Exception as e:
        return jsonify({
            "error": f"Failed to get model info: {str(e)}"
        }), 500

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
