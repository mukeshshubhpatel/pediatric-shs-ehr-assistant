from pinecone import Pinecone
import openai
from typing import List, Dict, Any, Optional
import pandas as pd
import hashlib
import json
import time
from config import config
import logging

logger = logging.getLogger(__name__)

class VectorDatabase:
    def __init__(self):
        """Initialize Pinecone connection with your existing index"""
        
        # Initialize Pinecone with your configuration
        self.pc = Pinecone(api_key=config.PINECONE_API_KEY)

        # Connect to your existing index
        self.index = self.pc.Index(
            config.PINECONE_INDEX_NAME,
            host=config.PINECONE_HOST
        )
        
        self.namespace = config.PINECONE_NAMESPACE
        self.dimension = config.EMBEDDING_DIMENSION
        
        # Initialize OpenAI for fallback/generation
        self.openai_client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
        
        # Get index stats
        try:
            stats = self.index.describe_index_stats()
            self.total_vectors = stats.get('total_vector_count', 0)
            logger.info(f"✅ Connected to Pinecone index: {config.PINECONE_INDEX_NAME}")
            logger.info(f"📊 Total vectors in index: {self.total_vectors:,}")
            
            # Check if namespace exists
            if config.PINECONE_NAMESPACE in stats.get('namespaces', {}):
                namespace_stats = stats['namespaces'][config.PINECONE_NAMESPACE]
                logger.info(f"📁 Vectors in '{config.PINECONE_NAMESPACE}' namespace: {namespace_stats.get('vector_count', 0):,}")
            else:
                logger.warning(f"⚠️ Namespace '{config.PINECONE_NAMESPACE}' not found. Will create on first upsert.")
        except Exception as e:
            logger.error(f"❌ Error connecting to Pinecone: {e}")
            raise
        
    def get_embedding(self, text: str) -> List[float]:
        """
        Generate embedding using Pinecone's llama-text-embed-v2 model
        or fallback to OpenAI embeddings if needed
        """
        try:
            # Using Pinecone's inference API for embeddings
            # This uses the llama-text-embed-v2 model
            embedding = self.pc.inference.embed(
                model=config.EMBEDDING_MODEL,
                inputs=[text],
                parameters={
                    "input_type": "passage"  # For document embeddings
                }
            )
            return embedding[0]['values']
            
        except Exception as e:
            logger.warning(f"Pinecone embedding failed, falling back to OpenAI: {e}")
            # Fallback to OpenAI embedding, truncated to match the Pinecone index dimension
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=text,
                dimensions=self.dimension
            )
            return response.data[0].embedding
    
    def get_query_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a query using Pinecone's llama-text-embed-v2 model
        """
        try:
            # Using Pinecone's inference API for query embeddings
            embedding = self.pc.inference.embed(
                model=config.EMBEDDING_MODEL,
                inputs=[text],
                parameters={
                    "input_type": "query"  # For query embeddings
                }
            )
            return embedding[0]['values']
            
        except Exception as e:
            logger.warning(f"Pinecone query embedding failed, falling back to OpenAI: {e}")
            # Fallback to OpenAI embedding, truncated to match the Pinecone index dimension
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=text,
                dimensions=self.dimension
            )
            return response.data[0].embedding
    
    def index_ehr_record(self, record: Dict[str, Any]) -> str:
        """Index a single EHR record with rich metadata"""
        
        # Create comprehensive text for embedding
        text_for_embedding = f"""
        Patient {record.get('MRN', '')}: 
        Age {record.get('Child_Age', '')} years, {record.get('Child_Gender', '')}.
        Exposure: {record.get('Exposure_Type', '')} at {record.get('Exposure_Frequency', '')} frequency.
        Smoker relation: {record.get('Smoker_Relation', '')} ({record.get('Pack_Years_Household', '')} pack-years).
        Symptoms: {record.get('Chief_Complaint', '')}. 
        Active problems: {record.get('Active_Problems', '')}.
        Clinical assessment: {record.get('Clinical_Assessment', '')}.
        Risk: {record.get('Risk_Stratification', '')}.
        """
        
        # Generate embedding using llama-text-embed-v2
        embedding = self.get_embedding(text_for_embedding)
        
        # Create unique ID using MRN and age for consistency
        unique_id = hashlib.md5(
            f"{record.get('MRN', '')}_{record.get('Child_Age', '')}_{record.get('Child_Gender', '')}".encode()
        ).hexdigest()
        
        # Prepare metadata (include all fields for retrieval)
        metadata = {
            'mrn': str(record.get('MRN', '')),
            'age': str(record.get('Child_Age', '')),
            'gender': str(record.get('Child_Gender', '')),
            'exposure_type': str(record.get('Exposure_Type', '')),
            'exposure_frequency': str(record.get('Exposure_Frequency', '')),
            'smoker_relation': str(record.get('Smoker_Relation', '')),
            'pack_years': str(record.get('Pack_Years_Household', '')),
            'symptoms': str(record.get('Chief_Complaint', ''))[:200],
            'active_problems': str(record.get('Active_Problems', '')),
            'icd10': str(record.get('ICD10_Codes', '')),
            'medications': str(record.get('Medications', '')),
            'labs': str(record.get('Labs_Result', ''))[:200],
            'clinical_assessment': str(record.get('Clinical_Assessment', ''))[:300],
            'treatment_plan': str(record.get('Treatment_Plan', ''))[:300],
            'risk_stratification': str(record.get('Risk_Stratification', '')),
            'er_visits': str(record.get('ER_Visits_12mo', '')),
            'hospitalizations': str(record.get('Hospitalizations_12mo', '')),
            'weight_kg': str(record.get('Weight_kg', '')),
            'height_cm': str(record.get('Height_cm', '')),
            'bmi_percentile': str(record.get('BMI_Percentile', '')),
            'o2_sat': str(record.get('O2_Sat', '')),
            'pft_fev1': str(record.get('PFT_FEV1', '')),
            'pft_fvc': str(record.get('PFT_FVC', ''))
        }
        
        # Filter out None/NaN values
        metadata = {k: v for k, v in metadata.items() if v and v != 'nan' and v != 'None'}
        
        try:
            # Upsert to Pinecone
            self.index.upsert(
                vectors=[(unique_id, embedding, metadata)],
                namespace=self.namespace
            )
            logger.debug(f"✅ Indexed record: {record.get('MRN')}")
            return unique_id
        except Exception as e:
            logger.error(f"❌ Failed to index record {record.get('MRN')}: {e}")
            raise
    
    def query_similar(self, query_text: str, top_k: int = 5, filter: Optional[Dict] = None) -> List[Dict]:
        """Query Pinecone for similar records using llama-text-embed-v2"""
        
        # Generate query embedding
        query_embedding = self.get_query_embedding(query_text)
        
        try:
            # Query the index
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True,
                namespace=self.namespace,
                filter=filter
            )
            
            return [
                {
                    'id': match['id'],
                    'score': match['score'],
                    'metadata': match['metadata']
                }
                for match in results['matches']
            ]
            
        except Exception as e:
            logger.error(f"❌ Query failed: {e}")
            raise
    
    def query_by_mrn(self, mrn: str) -> List[Dict]:
        """Query records by MRN using metadata filtering"""
        try:
            results = self.index.query(
                vector=[0] * self.dimension,  # Dummy vector, we're using filter only
                top_k=10,
                include_metadata=True,
                namespace=self.namespace,
                filter={'mrn': {'$eq': mrn}}
            )
            
            return [
                {
                    'id': match['id'],
                    'score': match['score'],
                    'metadata': match['metadata']
                }
                for match in results['matches']
            ]
        except Exception as e:
            logger.error(f"❌ Query by MRN failed: {e}")
            return []
    
    def delete_records_by_mrn(self, mrn: str) -> bool:
        """Delete all records for a specific MRN"""
        try:
            # First, get all vector IDs for this MRN
            results = self.query_by_mrn(mrn)
            if not results:
                return True
            
            vector_ids = [r['id'] for r in results]
            self.index.delete(ids=vector_ids, namespace=self.namespace)
            logger.info(f"✅ Deleted {len(vector_ids)} records for MRN {mrn}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Delete failed: {e}")
            return False
    
    def batch_index(self, records: List[Dict], batch_size: int = 50) -> Dict:
        """Batch index multiple records"""
        total = len(records)
        success = 0
        failed = 0
        
        logger.info(f"📊 Starting batch indexing of {total} records...")
        
        for i in range(0, total, batch_size):
            batch = records[i:i+batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(total + batch_size - 1)//batch_size}")
            
            for record in batch:
                try:
                    self.index_ehr_record(record)
                    success += 1
                except Exception as e:
                    logger.error(f"Failed to index record {record.get('MRN')}: {e}")
                    failed += 1
            
            # Small delay to avoid rate limiting
            time.sleep(0.5)
        
        return {
            'total': total,
            'success': success,
            'failed': failed,
            'success_rate': f"{(success/total)*100:.2f}%"
        }
    
    def get_index_stats(self) -> Dict:
        """Get statistics about the index"""
        try:
            stats = self.index.describe_index_stats()
            return {
                'index_name': config.PINECONE_INDEX_NAME,
                'total_vector_count': stats.get('total_vector_count', 0),
                'dimension': stats.get('dimension', self.dimension),
                'namespaces': {
                    ns: dict(summary) for ns, summary in stats.get('namespaces', {}).items()
                },
                'record_count': 10912  # Your database record count
            }
        except Exception as e:
            logger.error(f"❌ Failed to get index stats: {e}")
            return {
                'index_name': config.PINECONE_INDEX_NAME,
                'error': str(e)
            }
    
    def semantic_search(self, query: str, top_k: int = 5, filters: Optional[Dict] = None) -> List[Dict]:
        """Perform semantic search with optional filters"""
        results = self.query_similar(query, top_k, filters)
        
        # Enrich results with metadata
        enriched_results = []
        for result in results:
            metadata = result['metadata']
            enriched_results.append({
                'similarity_score': result['score'],
                'patient_data': {
                    'mrn': metadata.get('mrn'),
                    'age': metadata.get('age'),
                    'gender': metadata.get('gender'),
                    'risk': metadata.get('risk_stratification'),
                    'exposure': metadata.get('exposure_type'),
                    'symptoms': metadata.get('symptoms'),
                    'clinical_assessment': metadata.get('clinical_assessment'),
                    'treatment_plan': metadata.get('treatment_plan')
                }
            })
        
        return enriched_results