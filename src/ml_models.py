# src/ml_models.py
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
import joblib
import json
from datetime import datetime
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
import config

class DrugDetectionML:
    def __init__(self):
        self.models = {}
        self.feature_extractor = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def prepare_training_data(self, scraped_data):
        """Prepare training data from scraped messages."""
        X = []
        y = []
        
        for message in scraped_data:
            if message.get('text') and message.get('detections'):
                # Extract features
                features = self.feature_extractor.extract_features(message['text'])
                
                # Create label (1 if drug detected, 0 otherwise)
                label = 1 if message['detections'].get('detected', False) else 0
                
                # Convert features dict to array
                feature_vector = list(features.values())
                
                X.append(feature_vector)
                y.append(label)
        
        return np.array(X), np.array(y)
    
    def train_models(self, X, y):
        """Train multiple ML models."""
        print("🤖 Training machine learning models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define simplified models for faster training
        model_configs = {
            'random_forest': {
                'model': RandomForestClassifier(random_state=42, n_estimators=100),
                'params': {
                    'max_depth': [10, None],
                    'min_samples_split': [2, 5]
                }
            },
            'gradient_boost': {
                'model': GradientBoostingClassifier(random_state=42, n_estimators=100),
                'params': {
                    'learning_rate': [0.1, 0.15],
                    'max_depth': [3, 5]
                }
            }
        }
        
        # Train each model
        for name, config in model_configs.items():
            print(f"🔧 Training {name}...")
            
            # Grid search for best parameters
            grid_search = GridSearchCV(
                config['model'], 
                config['params'], 
                cv=3, 
                scoring='roc_auc',
                n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            y_pred = grid_search.predict(X_test)
            y_prob = grid_search.predict_proba(X_test)[:, 1]
            
            # Store the best model
            self.models[name] = {
                'model': grid_search.best_estimator_,
                'best_params': grid_search.best_params_,
                'cv_score': grid_search.best_score_,
                'test_auc': roc_auc_score(y_test, y_prob),
                'requires_scaling': False
            }
            
            print(f"✅ {name} - CV Score: {grid_search.best_score_:.3f}, Test AUC: {roc_auc_score(y_test, y_prob):.3f}")
        
        self.is_trained = True
        print("🎉 All models trained successfully!")
        
        return X_test, y_test
    
    def save_models(self, filepath_prefix="drug_detection_ml"):
        """Save trained models to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save to models directory
        model_path = config.MODELS_DIR / f"{filepath_prefix}_models_{timestamp}.pkl"
        scaler_path = config.MODELS_DIR / f"{filepath_prefix}_scaler_{timestamp}.pkl"
        
        joblib.dump(self.models, model_path)
        joblib.dump(self.scaler, scaler_path)
        
        print(f"💾 Models saved: {model_path}")
        return model_path, scaler_path
