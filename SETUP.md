# CardioSense - Complete Setup Guide

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.8+
- Node.js 16+
- Git

### Backend Setup

1. **Navigate to backend directory:**
```bash
cd CardioSense/backend
```

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Set environment variables:**
```bash
# Create .env file
echo "PORT=5000" > .env
echo "DEBUG=True" >> .env
```

5. **Start the backend server:**
```bash
python app.py
```

### Frontend Setup

1. **Navigate to frontend directory:**
```bash
cd CardioSense/frontend
```

2. **Install dependencies:**
```bash
npm install
```

3. **Start the development server:**
```bash
npm run dev
```

## 📁 Project Structure

```
CardioSense/
├── backend/
│   ├── app.py                 # Flask main application
│   ├── requirements.txt       # Python dependencies
│   ├── models/
│   │   ├── heart_predictor.py # ML model implementation
│   │   └── __init__.py
│   ├── routes/
│   │   ├── predictions.py     # API endpoints
│   │   └── __init__.py
│   ├── services/
│   │   ├── ecg_processor.py   # NeuroKit2 ECG processing
│   │   ├── data_loader.py     # Dataset utilities
│   │   └── __init__.py
│   └── utils/
│       └── __init__.py
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Navbar.jsx
│   │   │   ├── ECGUploader.jsx
│   │   │   ├── RiskDisplay.jsx
│   │   │   └── Heart3DViewer.jsx
│   │   ├── pages/
│   │   │   ├── HomePage.jsx
│   │   │   ├── ECGUploader.jsx
│   │   │   ├── RiskDisplay.jsx
│   │   │   └── Heart3DViewer.jsx
│   │   ├── services/
│   │   │   └── api.js
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── index.html
│   └── package.json
├── data/
│   ├── heartbeat/
│   └── heart_failure/
└── README.md
```

## 🎯 Features

### Backend Features
- **Flask REST API** with CORS support
- **NeuroKit2 ECG Processing** for signal analysis
- **Logistic Regression ML Model** for risk prediction
- **Real-time ECG Feature Extraction**
- **Clinical Data Integration**
- **RESTful API Endpoints**

### Frontend Features
- **React with Tailwind CSS** for modern UI
- **Three.js 3D Heart Visualization**
- **Real-time ECG Upload & Processing**
- **Interactive Risk Display**
- **Responsive Design**

## 🔧 API Endpoints

### Backend Endpoints
- `GET /api/health` - Health check
- `POST /api/predict` - Predict heart attack risk
- `POST /api/train` - Train ML model
- `GET /api/model-status` - Check model status

### Frontend Routes
- `/` - Home page
- `/upload` - ECG upload interface
- `/risk` - Risk prediction display
- `/3d-heart` - 3D heart visualization

## 🧪 Testing

### Backend Testing
```bash
# Test API endpoints
curl -X GET http://localhost:5000/api/health

# Test prediction endpoint
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"clinical_data": {"age": 45, "sex": 1, "cholesterol": 200}}'
```

### Frontend Testing
```bash
# Test React components
npm run dev
# Visit http://localhost:3000
```

## 📊 Data Sources

- **Heartbeat ECG Dataset** - MIT-BIH Arrhythmia Database
- **UCI Heart Failure Dataset** - Clinical records
- **NeuroKit2** - ECG signal processing
- **Three.js** - 3D heart visualization

## 🚀 Deployment

### Backend Deployment
```bash
# Production deployment
gunicorn app:app --bind 0.0.0.0:5000
```

### Frontend Deployment
```bash
# Build for production
npm run build
```

## 🔍 Troubleshooting

### Common Issues
1. **CORS Error**: Ensure backend is running on port 5000
2. **Module Not Found**: Run `npm install` in frontend directory
3. **Python Dependencies**: Use virtual environment for backend

### Support
- Check logs in browser console
- Check backend logs in terminal
- Verify all services are running

## 📈 Performance Tips

- Use production builds for deployment
- Implement caching for API responses
- Optimize 3D models for web
- Use lazy loading for components

## 🎨 Customization

- Modify color schemes in tailwind.config.js
- Update API endpoints in services/api.js
- Customize 3D heart models in Heart3DViewer.jsx
- Add new features to backend routes

## 📞 Support

For issues or questions, please refer to the GitHub repository or contact the development team.
