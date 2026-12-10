from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_caching import Cache
import json
from rag_chain import RAGChain
from ehr_processor import EHRProcessor
from clinician_tools import ClinicianTools
from vector_db import VectorDatabase
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)
cache = Cache(app, config={'CACHE_TYPE': 'simple'})

# Initialize services
rag = RAGChain()
ehr = EHRProcessor()
clinician_tools = ClinicianTools()
vector_db = VectorDatabase()

# Load EHR data on startup
ehr.load_data()

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'message': 'SHS Chatbot API is running'})

@app.route('/api/parent/chat', methods=['POST'])
def parent_chat():
    """Parent-facing chat endpoint"""
    try:
        data = request.json
        query = data.get('query', '')
        patient_mrn = data.get('patient_mrn', None)
        history = data.get('history', [])

        if not query:
            return jsonify({'error': 'Query is required'}), 400

        # Process chat
        response = rag.parent_chat(query, patient_mrn, history)
        
        # Log interaction
        logger.info(f"Parent chat: {query[:50]}... MRN: {patient_mrn}")
        
        return jsonify(response)
    
    except Exception as e:
        logger.error(f"Error in parent chat: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/clinician/patient/<mrn>', methods=['GET'])
def clinician_patient_view(mrn):
    """Clinician view for a specific patient"""
    try:
        query_type = request.args.get('type', 'summary')
        response = rag.clinician_query(mrn, query_type)
        
        if 'error' in response:
            return jsonify(response), 404
        
        return jsonify(response)
    
    except Exception as e:
        logger.error(f"Error in clinician view: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/clinician/dashboard', methods=['GET'])
def clinician_dashboard():
    """Get dashboard statistics"""
    try:
        data = clinician_tools.get_dashboard_data()
        return jsonify(data)
    
    except Exception as e:
        logger.error(f"Error in dashboard: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/clinician/high-risk', methods=['GET'])
def get_high_risk_patients():
    """Get all high-risk patients"""
    try:
        patients = clinician_tools.get_high_risk_cases()
        return jsonify({
            'count': len(patients),
            'patients': patients
        })
    
    except Exception as e:
        logger.error(f"Error getting high-risk patients: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/ehr/search', methods=['POST'])
def search_ehr():
    """Search EHR records"""
    try:
        data = request.json
        query = data.get('query', '')
        limit = data.get('limit', 20)
        
        # Search in Pinecone
        results = vector_db.query_similar(query, top_k=limit)
        
        # Get full records for matched patients
        patients = []
        for result in results:
            mrn = result['metadata'].get('mrn')
            if mrn:
                patient = ehr.get_patient_by_mrn(mrn)
                if patient:
                    patient['similarity_score'] = result['score']
                    patients.append(patient)
        
        return jsonify({
            'query': query,
            'results': patients,
            'count': len(patients)
        })
    
    except Exception as e:
        logger.error(f"Error in search: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/ehr/predict/<mrn>', methods=['GET'])
def predict_risk(mrn):
    """Predict risk for a patient"""
    try:
        patient = ehr.get_patient_by_mrn(mrn)
        if not patient:
            return jsonify({'error': 'Patient not found'}), 404
        
        prediction = rag.predictor.predict_risk(patient)
        return jsonify({
            'mrn': mrn,
            'prediction': prediction
        })
    
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/ehr/index', methods=['POST'])
def index_ehr_data():
    """Index EHR data into Pinecone"""
    try:
        df = ehr.df
        if df is None:
            ehr.load_data()
            df = ehr.df
        
        # Index each record
        indexed = []
        for _, record in df.iterrows():
            doc_id = vector_db.index_ehr_record(record.to_dict())
            indexed.append(doc_id)
        
        return jsonify({
            'message': f'Successfully indexed {len(indexed)} records',
            'count': len(indexed)
        })
    
    except Exception as e:
        logger.error(f"Error indexing: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/ehr/intervention/<mrn>', methods=['GET'])
def get_interventions(mrn):
    """Get intervention recommendations"""
    try:
        interventions = clinician_tools.get_intervention_recommendations(mrn)
        return jsonify(interventions)
    
    except Exception as e:
        logger.error(f"Error getting interventions: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/ehr/export', methods=['GET'])
def export_data():
    """Export EHR data"""
    try:
        format = request.args.get('format', 'json')
        mrn = request.args.get('mrn', None)
        
        data = clinician_tools.export_report(mrn, format)
        return data, 200, {'Content-Type': 'application/json' if format == 'json' else 'text/csv'}
    
    except Exception as e:
        logger.error(f"Error exporting: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get vector database stats"""
    try:
        stats = vector_db.get_index_stats()
        return jsonify(stats)
    
    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Index EHR data on startup if not already indexed
    try:
        stats = vector_db.get_index_stats()
        if stats['total_vector_count'] == 0:
            logger.info("Indexing EHR data...")
            df = ehr.df
            if df is not None:
                for _, record in df.iterrows():
                    vector_db.index_ehr_record(record.to_dict())
            logger.info("Indexing complete")
    except:
        logger.warning("Could not check index stats or index data")
    
    app.run(debug=True, host='0.0.0.0', port=5000)