import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000';

const client = axios.create({
  baseURL: API_BASE_URL,
  headers: { 'Content-Type': 'application/json' }
});

export const sendParentMessage = async (query, patientMrn, history = []) => {
  const response = await client.post('/api/parent/chat', {
    query,
    patient_mrn: patientMrn,
    history
  });
  return response.data;
};

export const sendClinicianQuery = async (mrn, queryType) => {
  const response = await client.get(`/api/clinician/patient/${mrn}`, {
    params: { type: queryType }
  });
  return response.data;
};

export const getDashboardData = async () => {
  const response = await client.get('/api/clinician/dashboard');
  return response.data;
};

export const getHighRiskPatients = async () => {
  const response = await client.get('/api/clinician/high-risk');
  return response.data;
};

export const getInterventions = async (mrn) => {
  const response = await client.get(`/api/ehr/intervention/${mrn}`);
  return response.data;
};

export const predictRisk = async (mrn) => {
  const response = await client.get(`/api/ehr/predict/${mrn}`);
  return response.data;
};

export const searchEhr = async (query, limit = 20) => {
  const response = await client.post('/api/ehr/search', { query, limit });
  return response.data;
};

export const indexEhrData = async () => {
  const response = await client.post('/api/ehr/index');
  return response.data;
};

export const getVectorDbStats = async () => {
  const response = await client.get('/api/stats');
  return response.data;
};

export const checkHealth = async () => {
  const response = await client.get('/api/health');
  return response.data;
};

export default client;
