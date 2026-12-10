from typing import Dict, List, Any
from vector_db import VectorDatabase
from llm_service import LLMService
from ehr_processor import EHRProcessor
from prediction_service import RiskPredictionService
from config import config

class RAGChain:
    def __init__(self):
        self.vector_db = VectorDatabase()
        self.llm = LLMService()
        self.ehr = EHRProcessor()
        self.predictor = RiskPredictionService()
        
    def parent_chat(self, query: str, patient_mrn: str = None, history: List[Dict] = None) -> Dict:
        """End-to-end chat for parent interaction"""

        # 1. Retrieve similar cases
        similar_cases = self.vector_db.query_similar(query, top_k=config.MAX_RETRIEVAL_DOCS)
        
        # 2. Get patient data if MRN provided
        patient_data = None
        if patient_mrn:
            patient_data = self.ehr.get_patient_by_mrn(patient_mrn)
        
        # 3. Get risk prediction if patient data available
        risk_prediction = None
        if patient_data:
            risk_prediction = self.predictor.predict_risk(patient_data)
            
            # Update patient data with prediction
            if risk_prediction and 'predicted_risk' in risk_prediction:
                patient_data['Predicted_Risk'] = risk_prediction['predicted_risk']
                patient_data['Risk_Confidence'] = risk_prediction['confidence']
        
        # 4. Generate response
        response = self.llm.generate_parent_response(
            query=query,
            context=similar_cases,
            patient_data=patient_data,
            history=history
        )
        
        # 5. Add additional insights
        if risk_prediction:
            response['risk_prediction'] = {
                'level': risk_prediction['predicted_risk'],
                'confidence': risk_prediction['confidence'],
                'factors': risk_prediction['factors']
            }
        
        # 6. Add red flag if critical
        if patient_data and patient_data.get('Risk_Stratification') in ['HIGH', 'CRITICAL']:
            response['alert'] = self.llm.generate_red_flag_alert(patient_data)
            response['requires_immediate_action'] = True
        else:
            response['requires_immediate_action'] = False
        
        return response
    
    def clinician_query(self, mrn: str, query_type: str = 'summary') -> Dict:
        """End-to-end query for clinician use"""
        
        # 1. Get patient data
        patient_data = self.ehr.get_patient_by_mrn(mrn)
        if not patient_data:
            return {'error': f'Patient MRN {mrn} not found'}
        
        # 2. Get risk prediction
        risk_prediction = self.predictor.predict_risk(patient_data)
        
        # 3. Find similar cases
        query_text = f"{patient_data.get('Chief_Complaint')} {patient_data.get('Active_Problems')}"
        similar_cases = self.vector_db.query_similar(query_text, top_k=3)
        
        # 4. Generate appropriate response based on type
        if query_type == 'summary':
            clinical_output = self.llm.generate_clinician_summary(patient_data)
        elif query_type == 'care_plan':
            clinical_output = self.llm.generate_care_plan(patient_data, similar_cases)
        else:
            clinical_output = {'clinical_summary': 'Invalid query type'}
        
        # 5. Combine results
        return {
            'patient_data': patient_data,
            'risk_prediction': risk_prediction,
            'similar_cases': similar_cases,
            'clinical_output': clinical_output,
            'recommendations': {
                'immediate_actions': self._get_immediate_actions(patient_data),
                'follow_up': self._get_follow_up_schedule(patient_data)
            }
        }
    
    def _get_immediate_actions(self, patient_data: Dict) -> List[str]:
        """Get immediate actions based on patient data"""
        actions = []
        
        if patient_data.get('Risk_Stratification') == 'CRITICAL':
            actions.append('🚨 IMMEDIATE: Patient needs urgent evaluation - consider hospitalization')
            actions.append('Monitor O2 saturation closely - provide supplemental O2 if < 92%')
        elif patient_data.get('Risk_Stratification') == 'HIGH':
            actions.append('Schedule urgent follow-up within 1-2 weeks')
            actions.append('Optimize controller medications (ICS/LABA)')
            actions.append('Refer to pediatric pulmonology if not already done')
        elif patient_data.get('Risk_Stratification') == 'MODERATE':
            actions.append('Schedule follow-up within 1 month')
            actions.append('Reinforce smoking cessation counseling for household members')
            actions.append('Consider PFTs if symptomatic')
        
        # Common actions
        actions.append('Implement strict smoke-free home and car policy')
        actions.append('Provide smoking cessation resources for all smokers in household')
        actions.append('Consider nicotine replacement therapy for parents (refer to quitline)')
        
        return actions
    
    def _get_follow_up_schedule(self, patient_data: Dict) -> Dict:
        """Generate follow-up schedule based on risk"""
        risk = patient_data.get('Risk_Stratification', 'LOW')
        
        schedules = {
            'CRITICAL': {
                'interval': 'Weekly',
                'specialist': 'Pediatric Pulmonologist & Social Work',
                'monitoring': 'Daily peak flow, O2 saturation, symptom diary'
            },
            'HIGH': {
                'interval': 'Bi-weekly to monthly',
                'specialist': 'Pediatric Pulmonologist',
                'monitoring': 'Weekly peak flow, symptom diary'
            },
            'MODERATE': {
                'interval': 'Monthly to quarterly',
                'specialist': 'Pediatrician',
                'monitoring': 'Monthly symptom review'
            },
            'LOW': {
                'interval': 'Quarterly',
                'specialist': 'Pediatrician',
                'monitoring': 'Symptom monitoring as needed'
            },
            'NONE': {
                'interval': 'Annual wellness visit',
                'specialist': 'None needed',
                'monitoring': 'Routine health maintenance'
            }
        }
        
        return schedules.get(risk, schedules['LOW'])