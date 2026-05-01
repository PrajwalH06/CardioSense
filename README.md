# CardioSense — AI Heart Attack Risk Predictor

A full-stack AI application that predicts heart attack risk using clinical patient data. Features a modern dark-themed UI with animated ECG visualization and an interactive risk gauge.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-API-000000?style=flat-square&logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)

---

## ✨ Features

- **Clinical Risk Prediction** — Enter 12 patient parameters for instant AI analysis
- **Animated ECG Strip** — Real-time PQRST waveform visualization in the hero section
- **Animated Risk Gauge** — Smooth arc gauge showing risk percentage with color coding
- **Model Info Dashboard** — Live status cards showing model readiness and feature count
- **Sample Data Loader** — One-click demo with realistic patient values
- **Fully Local** — All data stays on your machine; no external API calls

## 🏗️ Architecture

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Backend** | Python Flask | REST API + serves frontend |
| **ML Model** | Logistic Regression (scikit-learn) | Heart failure risk classification |
| **ECG Processing** | NeuroKit2 | ECG signal feature extraction |
| **Frontend** | Vanilla HTML/CSS/JS | Modern glassmorphism dark UI |

## 📁 Project Structure

```
CardioSense/
├── backend/
│   ├── app.py                    # Flask application (serves API + frontend)
│   ├── clinical_model.py         # ClinicalHeartPredictor class
│   ├── heart_predictor.py        # HeartAttackPredictor class
│   ├── process_data.py           # Dataset preprocessing pipeline
│   ├── test_process.py           # Processing tests
│   ├── requirements.txt          # Python dependencies
│   ├── models/                   # Trained model artifacts (.joblib)
│   ├── routes/                   # API route blueprints
│   ├── services/                 # ECG processor & data loaders
│   └── utils/                    # Feature extraction utilities
├── frontend/
│   ├── templates/
│   │   └── index.html            # Main single-page application
│   └── static/
│       ├── css/style.css          # Design system & styles
│       └── js/
│           ├── app.js             # Form logic, API calls, gauge
│           └── ecg.js             # Animated ECG canvas
└── .gitignore
```

## 🚀 Quick Start

### 1. Clone & Setup Backend
```bash
git clone https://github.com/PrajwalH06/CardioSense.git
cd CardioSense/backend
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 2. Prepare Data
Download the [Heart Failure Clinical Records](https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-records-dataset) dataset and place the CSV in `backend/data/`, then run:
```bash
python process_data.py
```

### 3. Run the App
```bash
python app.py
```
Open **http://127.0.0.1:5000** in your browser.

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serves the frontend UI |
| `GET` | `/health` | Health check |
| `GET` | `/model_info` | Model status & top features |
| `GET` | `/api/status` | Backend version & model status |
| `POST` | `/predict` | Predict risk from clinical features |
| `POST` | `/process_ecg` | Extract features from raw ECG signal |
| `POST` | `/predict_from_ecg` | Combined ECG + clinical prediction |

## 📊 Clinical Input Parameters

| Parameter | Description | Example |
|-----------|-------------|---------|
| Age | Patient age in years | 55 |
| Anaemia | Decrease of red blood cells (0/1) | 0 |
| CPK Enzyme | Level of creatinine phosphokinase (mcg/L) | 580 |
| Diabetes | Has diabetes (0/1) | 0 |
| Ejection Fraction | Percentage of blood leaving the heart (%) | 38 |
| High Blood Pressure | Has hypertension (0/1) | 1 |
| Platelets | Platelet count (kiloplatelets/mL) | 265000 |
| Serum Creatinine | Level in blood (mg/dL) | 1.9 |
| Serum Sodium | Level in blood (mEq/L) | 130 |
| Sex | Female (0) / Male (1) | 1 |
| Smoking | Smokes (0/1) | 1 |
| Follow-up Period | Follow-up period in days | 4 |

## 📜 License

This project is for educational and research purposes.
