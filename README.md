# CardioSense - AI Heart Attack Risk Predictor

A full-stack AI application for predicting heart attack risk using ECG signal processing and clinical data.

## Architecture

- **Backend**: Python Flask API with NeuroKit2 for ECG processing
- **Frontend**: React with Three.js for 3D heart visualization
- **ML Model**: Logistic Regression trained on ECG features + clinical data

## Project Structure

```
CardioSense/
├── backend/
│   ├── app.py                 # Flask main application
│   ├── requirements.txt       # Python dependencies
│   ├── models/
│   │   ├── __init__.py
│   │   └── heart_predictor.py # ML model implementation
│   ├── routes/
│   │   ├── __init__.py
│   │   └── predictions.py     # API endpoints
│   ├── services/
│   │   ├── __init__.py
│   │   ├── ecg_processor.py   # NeuroKit2 ECG processing
│   │   └── data_loader.py     # Dataset loading utilities
│   └── utils/
│       ├── __init__.py
│       └── feature_extractor.py # Feature extraction utilities
├── frontend/
│   ├── package.json
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   ├── components/
│   │   │   ├── ECGUploader.jsx
│   │   │   ├── RiskDisplay.jsx
│   │   │   └── Heart3DViewer.jsx
│   │   └── services/
│   │       └── api.js
│   └── public/
└── data/
    ├── heartbeat/
    └── heart_failure/
```

## Setup Instructions

### Backend Setup
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

### Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

## API Endpoints

- `POST /api/predict` - Predict heart attack risk from ECG + clinical data
- `GET /api/health` - Health check endpoint
