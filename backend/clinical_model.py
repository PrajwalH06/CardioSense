import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os

class ClinicalHeartPredictor:
    def __init__(self):
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.is_trained = False
        
    def load_and_preprocess_data(self, data_path):
        """Load and preprocess clinical data"""
        print(f"Loading clinical data from: {data_path}")
        try:
            df = pd.read_csv(data_path)
            print(f"Data loaded with shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            
            # Handle categorical variables
            categorical_columns = df.select_dtypes(include=['object']).columns
            for col in categorical_columns:
                if col not in ['HeartDisease']:  # Don't encode target if it's categorical
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col].astype(str))
                    self.label_encoders[col] = le
                    print(f"Encoded {col}: {le.classes_}")
            
            # Separate features and target
            target_col = 'HeartDisease'
            if target_col not in df.columns:
                raise ValueError(f"Target column '{target_col}' not found in data")
            
            X = df.drop(columns=[target_col])
            y = df[target_col]
            
            print(f"Features shape: {X.shape}")
            print(f"Target distribution: {y.value_counts().to_dict()}")
            print(f"Feature columns: {list(X.columns)}")
            
            return X, y
            
        except Exception as e:
            print(f"Error loading/preprocessing data: {e}")
            return None, None
    
    def train(self, X, y):
        """Train the clinical model"""
        print("Starting clinical model training...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train the model
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # Evaluate the model
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Model Accuracy: {accuracy:.4f}")
        
        print("\\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        print("\\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5)
        print(f"\\nCross-validation scores: {cv_scores}")
        print(f"Average CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        self.is_trained = True
        self.feature_names = X.columns.tolist()
        
        return {
            'accuracy': accuracy,
            'cv_score_mean': cv_scores.mean(),
            'cv_score_std': cv_scores.std(),
            'feature_count': len(self.feature_names)
        }
    
    def predict(self, features):
        """Make prediction for heart disease risk"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Convert input to DataFrame if it's a dict
        if isinstance(features, dict):
            features_df = pd.DataFrame([features])
        else:
            features_df = pd.DataFrame([features], columns=self.feature_names)
        
        # Apply label encoding to categorical features
        for col, le in self.label_encoders.items():
            if col in features_df.columns:
                try:
                    features_df[col] = le.transform(features_df[col].astype(str))
                except ValueError:
                    # Handle unknown categories
                    features_df[col] = 0
        
        # Ensure all features are present
        for feature in self.feature_names:
            if feature not in features_df.columns:
                features_df[feature] = 0  # Default value for missing features
        
        # Scale features
        features_scaled = self.scaler.transform(features_df[self.feature_names])
        
        # Make prediction
        prediction = self.model.predict(features_scaled)[0]
        probability = self.model.predict_proba(features_scaled)[0]
        
        return {
            'prediction': int(prediction),
            'risk_probability': float(probability[1]),
            'risk_level': self._get_risk_level(probability[1])
        }
    
    def _get_risk_level(self, probability):
        """Convert probability to risk level"""
        if probability < 0.3:
            return "Low"
        elif probability < 0.7:
            return "Medium"
        else:
            return "High"
    
    def get_feature_importance(self):
        """Get feature importance from the trained model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        importance = np.abs(self.model.coef_[0])
        feature_importance = list(zip(self.feature_names, importance))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        return feature_importance
    
    def save_model(self, model_path):
        """Save the trained model and preprocessors"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model_data, model_path)
        print(f"Model saved to: {model_path}")
    
    def load_model(self, model_path):
        """Load a trained model and preprocessors"""
        try:
            model_data = joblib.load(model_path)
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.label_encoders = model_data.get('label_encoders', {})
            self.feature_names = model_data['feature_names']
            self.is_trained = model_data['is_trained']
            print(f"Model loaded from: {model_path}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

def main():
    """Main training pipeline for clinical model"""
    # Initialize predictor
    predictor = ClinicalHeartPredictor()
    
    # Set paths
    data_path = os.path.join('data', 'heart_failure_clinical_records_dataset.csv')
    model_save_path = os.path.join('models', 'clinical_heart_predictor.joblib')
    
    # Check if data exists
    if not os.path.exists(data_path):
        print(f"Data not found at {data_path}")
        return
    
    # Load and preprocess data
    X, y = predictor.load_and_preprocess_data(data_path)
    if X is None or y is None:
        print("Failed to load data. Exiting.")
        return
    
    # Train the model
    training_results = predictor.train(X, y)
    print("\\nTraining Results:")
    for key, value in training_results.items():
        print(f"{key}: {value}")
    
    # Display feature importance
    print("\\nTop 10 Most Important Features:")
    feature_importance = predictor.get_feature_importance()
    for i, (feature, importance) in enumerate(feature_importance[:10]):
        print(f"{i+1}. {feature}: {importance:.4f}")
    
    # Save the model
    predictor.save_model(model_save_path)
    
    # Test prediction with sample data
    print("\\nTesting prediction with sample data...")
    # Use mean values for numeric features
    sample_features = {}
    for feature in predictor.feature_names:
        if feature in X.columns:
            if X[feature].dtype in ['object', 'category']:
                sample_features[feature] = X[feature].mode()[0] if not X[feature].empty else 'Unknown'
            else:
                sample_features[feature] = X[feature].mean()
    
    prediction = predictor.predict(sample_features)
    print(f"Sample prediction: {prediction}")
    print(f"Sample features used: {sample_features}")

if __name__ == "__main__":
    main()
