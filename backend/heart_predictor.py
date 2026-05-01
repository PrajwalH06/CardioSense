import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os

class HeartAttackPredictor:
    def __init__(self):
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def load_and_preprocess_data(self, data_path):
        """
        Load and preprocess the merged cardio data for training.
        """
        print(f"Loading processed data from: {data_path}")
        try:
            df = pd.read_csv(data_path)
            print(f"Data loaded with shape: {df.shape}")
            
            # Handle missing values
            print("Handling missing values...")
            df = df.fillna(df.mean(numeric_only=True))
            
            # Separate features and target
            if 'target' in df.columns:
                target_col = 'target'
            elif 'DEATH_EVENT' in df.columns:
                target_col = 'DEATH_EVENT'
            else:
                # Try to find a suitable target column
                possible_targets = ['label', 'diagnosis', 'heart_disease', 'outcome']
                target_col = None
                for col in possible_targets:
                    if col in df.columns:
                        target_col = col
                        break
                
                if target_col is None:
                    raise ValueError("No suitable target column found. Expected 'target', 'DEATH_EVENT', or similar.")
            
            X = df.drop(columns=[target_col])
            y = df[target_col]
            
            # Ensure target is binary
            if y.nunique() > 2:
                print("Warning: Target has more than 2 unique values. Converting to binary.")
                y = (y > y.median()).astype(int)
            
            print(f"Features shape: {X.shape}")
            print(f"Target distribution: {y.value_counts().to_dict()}")
            
            # Remove non-numeric columns if any
            numeric_columns = X.select_dtypes(include=[np.number]).columns
            X = X[numeric_columns]
            print(f"Selected {len(numeric_columns)} numeric features")
            
            return X, y
            
        except Exception as e:
            print(f"Error loading/preprocessing data: {e}")
            return None, None
    
    def train(self, X, y):
        """
        Train the logistic regression model.
        """
        print("Starting model training...")
        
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
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5)
        print(f"\nCross-validation scores: {cv_scores}")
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
        """
        Make prediction for heart attack risk.
        
        Args:
            features: dict or array-like of feature values
        
        Returns:
            dict with prediction and probability
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Convert input to DataFrame if it's a dict
        if isinstance(features, dict):
            features_df = pd.DataFrame([features])
        else:
            features_df = pd.DataFrame([features], columns=self.feature_names)
        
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
        """
        Convert probability to risk level.
        """
        if probability < 0.3:
            return "Low"
        elif probability < 0.7:
            return "Medium"
        else:
            return "High"
    
    def get_feature_importance(self):
        """
        Get feature importance from the trained model.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        importance = np.abs(self.model.coef_[0])
        feature_importance = list(zip(self.feature_names, importance))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        return feature_importance
    
    def save_model(self, model_path):
        """
        Save the trained model and scaler.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, model_path)
        print(f"Model saved to: {model_path}")
    
    def load_model(self, model_path):
        """
        Load a trained model and scaler.
        """
        try:
            model_data = joblib.load(model_path)
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.is_trained = model_data['is_trained']
            print(f"Model loaded from: {model_path}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

def main():
    """
    Main training pipeline.
    """
    # Initialize predictor
    predictor = HeartAttackPredictor()
    
    # Set paths
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    processed_data_path = os.path.join(data_dir, 'processed_cardio_data.csv')
    model_save_path = os.path.join(os.path.dirname(__file__), 'models', 'heart_attack_predictor.joblib')
    
    # Ensure models directory exists
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    # Check if processed data exists
    if not os.path.exists(processed_data_path):
        print(f"Processed data not found at {processed_data_path}")
        print("Please run process_data.py first to generate processed data")
        return
    
    # Load and preprocess data
    X, y = predictor.load_and_preprocess_data(processed_data_path)
    if X is None or y is None:
        print("Failed to load data. Exiting.")
        return
    
    # Train the model
    training_results = predictor.train(X, y)
    print("\nTraining Results:")
    for key, value in training_results.items():
        print(f"{key}: {value}")
    
    # Display feature importance
    print("\nTop 10 Most Important Features:")
    feature_importance = predictor.get_feature_importance()
    for i, (feature, importance) in enumerate(feature_importance[:10]):
        print(f"{i+1}. {feature}: {importance:.4f}")
    
    # Save the model
    predictor.save_model(model_save_path)
    
    # Test prediction with sample data (using mean values)
    print("\nTesting prediction with sample data...")
    sample_features = X.mean().to_dict()
    prediction = predictor.predict(sample_features)
    print(f"Sample prediction: {prediction}")

if __name__ == "__main__":
    main()
