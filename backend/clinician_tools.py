from typing import Dict, List, Any
import pandas as pd
import json
from datetime import datetime
from ehr_processor import EHRProcessor, sanitize_for_json
from prediction_service import RiskPredictionService
from config import config

class ClinicianTools:
    def __init__(self):
        self.ehr = EHRProcessor()
        self.predictor = RiskPredictionService()
        
    def get_dashboard_data(self) -> Dict:
        """Generate comprehensive dashboard data"""
        
        # Load data
        df = self.ehr.df
        if df is None:
            self.ehr.load_data()
            df = self.ehr.df
        
        # Basic statistics
        stats = {
            'total_patients': len(df),
            'risk_distribution': self.ehr.get_risk_distribution(),
            'high_risk_patients': len(df[df['Risk_Stratification'].isin(['HIGH', 'CRITICAL'])]),
            'critical_patients': len(df[df['Risk_Stratification'] == 'CRITICAL']),
            'avg_age': df['Child_Age'].mean(),
            'age_range': (df['Child_Age'].min(), df['Child_Age'].max())
        }
        
        # Exposure analysis
        exposure_stats = {
            'daily_exposure': len(df[df['Exposure_Frequency'] == 'Daily']),
            'weekly_exposure': len(df[df['Exposure_Frequency'] == 'Weekly']),
            'occasional_exposure': len(df[df['Exposure_Frequency'] == 'Occasionally']),
            'no_exposure': len(df[df['Exposure_Frequency'] == 'None']),
            'home_exposure': len(df[df['Exposure_Type'] == 'Home Daily']) + len(df[df['Exposure_Type'] == 'Home Weekly']),
            'car_exposure': len(df[df['Exposure_Type'] == 'Car Daily']) + len(df[df['Exposure_Type'] == 'Car Weekly'])
        }
        
        # Clinical metrics
        clinical_metrics = {
            'avg_er_visits': df['ER_Visits_12mo'].mean(),
            'avg_hospitalizations': df['Hospitalizations_12mo'].mean(),
            'pneumonia_cases': len(df[df['Active_Problems'].str.contains('Pneumonia', na=False)]),
            'asthma_cases': len(df[df['Active_Problems'].str.contains('Asthma', na=False)]),
            'ear_infections': len(df[df['Active_Problems'].str.contains('Otitis|Ear', na=False)])
        }
        
        # Top conditions
        conditions = df['Active_Problems'].str.split(', ').explode().value_counts().head(10)
        
        return {
            'statistics': stats,
            'exposure_analysis': exposure_stats,
            'clinical_metrics': clinical_metrics,
            'top_conditions': conditions.to_dict(),
            'data_quality': self._get_data_quality(df)
        }
    
    def get_high_risk_cases(self) -> List[Dict]:
        """Get all high and critical risk patients"""
        df = self.ehr.df
        if df is None:
            self.ehr.load_data()
            df = self.ehr.df
        
        high_risk = df[df['Risk_Stratification'].isin(['HIGH', 'CRITICAL'])]
        return [sanitize_for_json(r) for r in high_risk.to_dict('records')]
    
    def get_intervention_recommendations(self, mrn: str) -> Dict:
        """Get specific intervention recommendations for a patient"""
        
        patient = self.ehr.get_patient_by_mrn(mrn)
        if not patient:
            return {'error': 'Patient not found'}
        
        risk = patient.get('Risk_Stratification', 'LOW')
        age = patient.get('Child_Age', 0)
        
        recommendations = {
            'smoking_cessation': {
                'priority': 'IMMEDIATE' if risk in ['HIGH', 'CRITICAL'] else 'HIGH',
                'resources': [
                    '1-800-QUIT-NOW (1-800-784-8669)',
                    'Smokefree.gov - 24/7 support',
                    'Local smoking cessation programs in your area'
                ],
                'intervention': 'Nicotine replacement therapy (patch/gum) for smokers in household'
            },
            'environmental': {
                'priority': 'IMMEDIATE',
                'actions': [
                    'Ban all indoor smoking',
                    'Ban smoking in vehicles with children',
                    'Wash all linens and surfaces to remove third-hand smoke residue',
                    'Use HEPA air purifiers in child\'s room',
                    'Create a "smoke-free zone" around the home'
                ]
            },
            'medical': {
                'priority': 'HIGH' if risk in ['HIGH', 'CRITICAL'] else 'MODERATE',
                'actions': [
                    f"{'Urgent' if risk in ['HIGH', 'CRITICAL'] else 'Routine'} pediatrician follow-up",
                    'Consider PFTs if age > 5 years',
                    'Update immunizations (pneumococcal, influenza)',
                    'Monitor growth and development closely'
                ],
                'specialist_referral': risk in ['HIGH', 'CRITICAL']
            }
        }
        
        # Age-specific recommendations
        if age < 2:
            recommendations['medical']['actions'].append('Monitor for SIDS risk factors')
            recommendations['medical']['actions'].append('Assess feeding and weight gain')
        elif age < 5:
            recommendations['medical']['actions'].append('Monitor for recurrent infections')
            recommendations['medical']['actions'].append('Consider ENT evaluation if frequent ear infections')
        else:
            recommendations['medical']['actions'].append('Pulmonary function testing')
            recommendations['medical']['actions'].append('Asthma screening if symptomatic')
        
        return {
            'patient': patient,
            'risk_level': risk,
            'recommendations': recommendations,
            'urgency': 'URGENT' if risk == 'CRITICAL' else ('HIGH' if risk == 'HIGH' else 'ROUTINE')
        }
    
    def export_report(self, mrn: str = None, format: str = 'json') -> str:
        """Export clinical report"""
        
        if mrn:
            data = self.ehr.get_patient_by_mrn(mrn)
            if format == 'json':
                return json.dumps(data, indent=2)
            elif format == 'csv':
                return pd.DataFrame([data]).to_csv()
            else:
                return 'Unsupported format'
        else:
            # Export all data
            df = self.ehr.df
            if df is None:
                self.ehr.load_data()
                df = self.ehr.df
            
            if format == 'json':
                return df.to_json(orient='records', indent=2)
            else:
                return df.to_csv()
    
    def _get_data_quality(self, df: pd.DataFrame) -> Dict:
        """Assess data quality"""
        return {
            'missing_values': df.isnull().sum().to_dict(),
            'complete_records': len(df.dropna()),
            'total_records': len(df),
            'completeness': (len(df.dropna()) / len(df)) * 100
        }