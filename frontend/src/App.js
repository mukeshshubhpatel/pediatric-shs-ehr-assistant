import React, { useState } from 'react';
import Chatbot from './Chatbot';
import ClinicianDashboard from './ClinicianDashboard';
import EHRSync from './EHRSync';
import './styles.css';

function App() {
  const [activeTab, setActiveTab] = useState('chatbot');
  const [patientMRN, setPatientMRN] = useState('');

  return (
    <div className="app-container">
      <header className="app-header">
        <h1>🫁 SHS Pediatric Health Assistant</h1>
        <div className="header-subtitle">
          Secondhand Smoke Exposure Clinical Decision Support
        </div>
      </header>
      
      <nav className="app-nav">
        <button 
          className={`nav-btn ${activeTab === 'chatbot' ? 'active' : ''}`}
          onClick={() => setActiveTab('chatbot')}
        >
          💬 Parent Chat
        </button>
        <button 
          className={`nav-btn ${activeTab === 'dashboard' ? 'active' : ''}`}
          onClick={() => setActiveTab('dashboard')}
        >
          📊 Clinician Dashboard
        </button>
        <button 
          className={`nav-btn ${activeTab === 'sync' ? 'active' : ''}`}
          onClick={() => setActiveTab('sync')}
        >
          🔄 EHR Sync
        </button>
      </nav>

      <main className="app-main">
        {activeTab === 'chatbot' && (
          <Chatbot patientMRN={patientMRN} setPatientMRN={setPatientMRN} />
        )}
        {activeTab === 'dashboard' && (
          <ClinicianDashboard patientMRN={patientMRN} />
        )}
        {activeTab === 'sync' && (
          <EHRSync />
        )}
      </main>
    </div>
  );
}

export default App;