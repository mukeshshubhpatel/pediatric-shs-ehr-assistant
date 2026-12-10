import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
import json
from typing import Dict, Any, List
from config import config

class RiskPredictionService:
    def __init__(self, model_path: str = None):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = [
            'Child_Age', 'Pack_Years_Household', 'Frequency_Score',
            'ER_Visits_12mo', 'Hospitalizations_12mo',
            'PFT_FEV1', 'PFT_FVC', 'BMI_Percentile'
        ]
        self.model_path = model_path or 'models/risk_predictor.pkl'
        self.scaler_path = model_path.replace('.pkl', '_scaler.pkl') if model_path else 'models/scaler.pkl'
        
    def prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """Prepare features for training or prediction"""
        # Fill missing values
        for col in self.feature_columns:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median() if col != 'Child_Age' else 0)
            else:
                df[col] = 0
        
        return df[self.feature_columns].values
    
    def train_model(self, df: pd.DataFrame) -> Dict:
        """Train the risk prediction model"""
        # Prepare features and target
        X = self.prepare_features(df)
        y = df['Risk_Score_Encoded']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            class_weight='balanced'
        )
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Save model and scaler
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.scaler, self.scaler_path)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'feature_importance': dict(zip(self.feature_columns, self.model.feature_importances_))
        }
    
    def predict_risk(self, patient_data: Dict[str, Any]) -> Dict:
        """Predict risk for a single patient"""
        if self.model is None:
            try:
                self.model = joblib.load(self.model_path)
                self.scaler = joblib.load(self.scaler_path)
            except:
                return {'error': 'Model not trained. Please train the model first.'}
        
        # Create feature vector
        features = np.array([[
            patient_data.get('Child_Age', 0),
            patient_data.get('Pack_Years_Household', 0),
            patient_data.get('Frequency_Score', 0),
            patient_data.get('ER_Visits_12mo', 0),
            patient_data.get('Hospitalizations_12mo', 0),
            patient_data.get('PFT_FEV1', 80),
            patient_data.get('PFT_FVC', 80),
            patient_data.get('BMI_Percentile', 50)
        ]])
        
        # Scale and predict
        features_scaled = self.scaler.transform(features)
        prediction = self.model.predict(features_scaled)
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        # Get risk level and confidence
        risk_encoder = joblib.load('models/risk_encoder.pkl') if hasattr(self, 'risk_encoder') else None
        
        return {
            'predicted_risk': prediction[0],
            'confidence': float(max(probabilities)),
            'probabilities': {
                'NONE': float(probabilities[0]) if len(probabilities) > 0 else 0,
                'LOW': float(probabilities[1]) if len(probabilities) > 1 else 0,
                'MODERATE': float(probabilities[2]) if len(probabilities) > 2 else 0,
                'HIGH': float(probabilities[3]) if len(probabilities) > 3 else 0,
                'CRITICAL': float(probabilities[4]) if len(probabilities) > 4 else 0
            },
            'factors': self._get_risk_factors(patient_data)
        }
    
    def _get_risk_factors(self, patient_data: Dict) -> List[str]:
        """Identify key risk factors"""
        factors = []
        
        if patient_data.get('Exposure_Type') == 'Home Daily':
            factors.append('Daily indoor SHS exposure')
        if patient_data.get('Exposure_Type') == 'Car Daily':
            factors.append('Daily exposure in confined vehicle space')
        if patient_data.get('Pack_Years_Household', 0) > 1.0:
            factors.append('Heavy household smoking (>1 pack-year)')
        if patient_data.get('ER_Visits_12mo', 0) >= 2:
            factors.append('Frequent ER visits for respiratory issues')
        if patient_data.get('Hospitalizations_12mo', 0) >= 1:
            factors.append('Recent hospitalizations')
        if patient_data.get('PFT_FEV1', 100) < 70:
            factors.append('Reduced lung function (FEV1 < 70%)')
        if patient_data.get('Child_Age', 0) < 2:
            factors.append('Infant/young child with developing lungs')
        if 'Asthma' in patient_data.get('Active_Problems', ''):
            factors.append('Pre-existing asthma diagnosis')
        if 'Pneumonia' in patient_data.get('Active_Problems', ''):
            factors.append('History of recurrent pneumonia')
        
        return factors
    
    def batch_predict(self, patients: List[Dict]) -> List[Dict]:
        """Predict risk for multiple patients"""
        return [self.predict_risk(p) for p in patients]