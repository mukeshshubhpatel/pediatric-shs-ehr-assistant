import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from sklearn.preprocessing import LabelEncoder
import json
from config import config


def sanitize_for_json(record: Dict) -> Dict:
    """Replace NaN/NaT values with None so the record survives strict JSON parsing.

    Pandas leaves float NaN in dicts derived from DataFrame rows, and Python's
    json module serializes that as a bare `NaN` token, which is invalid JSON
    and gets rejected by browsers' JSON.parse.
    """
    sanitized = {}
    for key, value in record.items():
        if isinstance(value, float) and pd.isna(value):
            sanitized[key] = None
        else:
            sanitized[key] = value
    return sanitized


class EHRProcessor:
    def __init__(self, file_path: str = None):
        self.file_path = file_path or config.EHR_DATA_PATH
        self.df = None
        self.risk_encoder = LabelEncoder()
        
    def load_data(self) -> pd.DataFrame:
        """Load EHR data from CSV with proper parsing"""
        try:
            self.df = pd.read_csv(self.file_path, delimiter='|')
            print(f"✅ Loaded {len(self.df)} records from {self.file_path}")
            
            # Convert numeric columns
            numeric_cols = ['Child_Age', 'Weight_kg', 'Height_cm', 'BMI_Percentile',
                           'BP_Systolic', 'BP_Diastolic', 'HR', 'RR', 'Temp_C',
                           'O2_Sat', 'Pack_Years_Household', 'Frequency_Score',
                           'PFT_FEV1', 'PFT_FVC', 'ER_Visits_12mo', 'Hospitalizations_12mo']
            
            for col in numeric_cols:
                if col in self.df.columns:
                    self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

            # Derive Exposure_Frequency from Exposure_Type (e.g. "Home Daily" -> "Daily")
            # The source CSV only stores the combined field.
            if 'Exposure_Type' in self.df.columns:
                freq_map = {'Occasional': 'Occasionally'}
                def _frequency(exposure_type):
                    if pd.isna(exposure_type):
                        return 'None'
                    last_word = str(exposure_type).split()[-1]
                    return freq_map.get(last_word, last_word)
                self.df['Exposure_Frequency'] = self.df['Exposure_Type'].apply(_frequency)

            # Encode risk categories
            self.df['Risk_Score_Encoded'] = self.risk_encoder.fit_transform(
                self.df['Risk_Stratification']
            )
            
            return self.df
            
        except FileNotFoundError:
            print(f"❌ File not found: {self.file_path}")
            print("   Please check the path or use the sample data generator.")
            return None
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return None
    
    def get_patient_by_mrn(self, mrn: str) -> Optional[Dict]:
        """Retrieve a specific patient record by MRN"""
        if self.df is None:
            self.load_data()
        
        record = self.df[self.df['MRN'] == mrn]
        if len(record) == 0:
            return None
        return sanitize_for_json(record.iloc[0].to_dict())
    
    def get_patients_by_risk(self, risk_level: str) -> List[Dict]:
        """Get all patients with a specific risk level"""
        if self.df is None:
            self.load_data()
        
        filtered = self.df[self.df['Risk_Stratification'] == risk_level]
        return [sanitize_for_json(r) for r in filtered.to_dict('records')]
    
    def get_risk_distribution(self) -> Dict:
        """Get distribution of risk categories"""
        if self.df is None:
            self.load_data()
        
        return self.df['Risk_Stratification'].value_counts().to_dict()
    
    def generate_patient_summary(self, mrn: str) -> Dict:
        """Generate a clinical summary for a patient"""
        patient = self.get_patient_by_mrn(mrn)
        if not patient:
            return None
        
        return {
            'mrn': patient['MRN'],
            'age': patient['Child_Age'],
            'gender': patient['Child_Gender'],
            'risk': patient['Risk_Stratification'],
            'exposure': f"{patient['Exposure_Type']} ({patient['Exposure_Frequency']})",
            'smoker': patient['Smoker_Relation'],
            'key_symptoms': patient['Chief_Complaint'],
            'active_problems': patient['Active_Problems'].split(', ') if patient['Active_Problems'] else [],
            'medications': patient['Medications'].split(', ') if patient['Medications'] != 'None' else [],
            'clinical_assessment': patient['Clinical_Assessment'],
            'treatment_plan': patient['Treatment_Plan'],
            'er_visits': patient['ER_Visits_12mo'],
            'hospitalizations': patient['Hospitalizations_12mo'],
            'pft': f"FEV1: {patient['PFT_FEV1']}%, FVC: {patient['PFT_FVC']}%" if patient['PFT_FEV1'] else 'N/A'
        }
    
    def get_clinical_statistics(self) -> Dict:
        """Generate clinical statistics for dashboard"""
        if self.df is None:
            self.load_data()
        
        stats = {
            'total_patients': len(self.df),
            'risk_distribution': self.get_risk_distribution(),
            'avg_age': self.df['Child_Age'].mean(),
            'age_distribution': {
                '0-2': len(self.df[self.df['Child_Age'] < 2]),
                '3-5': len(self.df[(self.df['Child_Age'] >= 3) & (self.df['Child_Age'] <= 5)]),
                '6-12': len(self.df[(self.df['Child_Age'] >= 6) & (self.df['Child_Age'] <= 12)]),
                '13-18': len(self.df[self.df['Child_Age'] > 12])
            },
            'common_symptoms': self.df['Active_Problems'].str.split(', ').explode().value_counts().head(10).to_dict(),
            'avg_er_visits': self.df['ER_Visits_12mo'].mean(),
            'avg_hospitalizations': self.df['Hospitalizations_12mo'].mean()
        }
        return stats