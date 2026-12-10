import os
from dotenv import load_dotenv
import pinecone
import openai

# Load environment variables
load_dotenv()

class Config:
    # ============ OPENAI CONFIGURATION ============
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
    OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')  # Your mini model
    
    # ============ PINECONE CONFIGURATION ============
    PINECONE_API_KEY = os.getenv('PINECONE_API_KEY')
    PINECONE_ENVIRONMENT = os.getenv('PINECONE_ENVIRONMENT', 'aws')
    PINECONE_INDEX_NAME = os.getenv('PINECONE_INDEX_NAME', 'secondhand-smoking-database')
    PINECONE_HOST = os.getenv('PINECONE_HOST', 'https://secondhand-smoking-database-73g0cht.svc.aped-4627-b74a.pinecone.io')
    PINECONE_CLOUD = os.getenv('PINECONE_CLOUD', 'aws')
    PINECONE_REGION = os.getenv('PINECONE_REGION', 'us-east-1')
    PINECONE_NAMESPACE = os.getenv('PINECONE_NAMESPACE', 'ehr_records')
    PINECONE_TIMEOUT = int(os.getenv('PINECONE_TIMEOUT', 30))
    
    # ============ EMBEDDING CONFIGURATION ============
    # Using llama-text-embed-v2 (Pinecone's native embedding model)
    EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'llama-text-embed-v2')
    EMBEDDING_DIMENSION = int(os.getenv('EMBEDDING_DIMENSION', 1024))  # llama-text-embed-v2 dimension
    EMBEDDING_PROVIDER = os.getenv('EMBEDDING_PROVIDER', 'pinecone')
    
    # ============ EHR DATA CONFIGURATION ============
    EHR_DATA_PATH = os.getenv('EHR_DATA_PATH', 'C:/Users/tus03886/Documents/Website/Secondhand_smoking_EHR_july_2026/Pediatric_ehr.csv')
    
    # ============ APPLICATION CONFIGURATION ============
    MAX_RETRIEVAL_DOCS = int(os.getenv('MAX_RETRIEVAL_DOCS', 5))
    CHUNK_SIZE = int(os.getenv('CHUNK_SIZE', 500))
    CHUNK_OVERLAP = int(os.getenv('CHUNK_OVERLAP', 50))
    
    # ============ SERVER CONFIGURATION ============
    FLASK_HOST = os.getenv('FLASK_HOST', '0.0.0.0')
    FLASK_PORT = int(os.getenv('FLASK_PORT', 5000))
    FLASK_DEBUG = os.getenv('FLASK_DEBUG', 'True').lower() == 'true'
    
    # ============ RISK THRESHOLDS ============
    RISK_THRESHOLDS = {
        'NONE': 0,
        'LOW': 20,
        'MODERATE': 40,
        'HIGH': 60,
        'CRITICAL': 80
    }
    
    # ============ VALIDATION ============
    @classmethod
    def validate(cls):
        """Validate that all required configurations are set"""
        required = [
            'OPENAI_API_KEY',
            'PINECONE_API_KEY',
            'EHR_DATA_PATH'
        ]
        
        missing = [key for key in required if not getattr(cls, key)]
        if missing:
            raise ValueError(f"Missing required configuration: {', '.join(missing)}")
        
        return True
    
    @classmethod
    def get_pinecone_config(cls):
        """Get Pinecone connection configuration"""
        return {
            'api_key': cls.PINECONE_API_KEY,
            'environment': cls.PINECONE_ENVIRONMENT,
            'cloud': cls.PINECONE_CLOUD,
            'region': cls.PINECONE_REGION,
            'host': cls.PINECONE_HOST,
            'timeout': cls.PINECONE_TIMEOUT
        }
    
    @classmethod
    def get_index_info(cls):
        """Get information about the Pinecone index"""
        return {
            'index_name': cls.PINECONE_INDEX_NAME,
            'namespace': cls.PINECONE_NAMESPACE,
            'dimension': cls.EMBEDDING_DIMENSION,
            'model': cls.EMBEDDING_MODEL,
            'record_count': 10912  # Your database record count
        }

# Global configuration instance
config = Config()

# Print configuration summary (without sensitive data)
print("="*50)
print("🚀 SHS Chatbot Configuration Loaded")
print("="*50)
print(f"📊 Pinecone Index: {config.PINECONE_INDEX_NAME}")
print(f"📚 Record Count: 10,912")
print(f"🔬 Embedding Model: {config.EMBEDDING_MODEL} ({config.EMBEDDING_DIMENSION} dims)")
print(f"🤖 OpenAI Model: {config.OPENAI_MODEL}")
print(f"📁 EHR Data: {config.EHR_DATA_PATH}")
print("="*50)