import React, { useState, useEffect, useCallback } from 'react';
import { getDashboardData, getHighRiskPatients, getInterventions } from './api';

function ClinicianDashboard({ patientMRN }) {
  const [dashboard, setDashboard] = useState(null);
  const [highRiskPatients, setHighRiskPatients] = useState([]);
  const [selectedMrn, setSelectedMrn] = useState(patientMRN || null);
  const [interventions, setInterventions] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadDashboard = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const [dashboardData, highRiskData] = await Promise.all([
        getDashboardData(),
        getHighRiskPatients()
      ]);
      setDashboard(dashboardData);
      setHighRiskPatients(highRiskData.patients || []);
    } catch (err) {
      console.error('Error loading dashboard:', err);
      setError('Could not load dashboard data. Is the backend running?');
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard]);

  useEffect(() => {
    if (patientMRN) {
      setSelectedMrn(patientMRN);
    }
  }, [patientMRN]);

  useEffect(() => {
    if (!selectedMrn) {
      setInterventions(null);
      return;
    }
    getInterventions(selectedMrn)
      .then(setInterventions)
      .catch((err) => {
        console.error('Error loading interventions:', err);
        setInterventions(null);
      });
  }, [selectedMrn]);

  if (isLoading) {
    return <div className="dashboard-container"><p>Loading dashboard...</p></div>;
  }

  if (error) {
    return (
      <div className="dashboard-container">
        <p className="dashboard-error">{error}</p>
        <button onClick={loadDashboard} className="refresh-btn">Retry</button>
      </div>
    );
  }

  const { statistics, exposure_analysis, clinical_metrics, top_conditions } = dashboard || {};

  return (
    <div className="dashboard-container">
      <div className="dashboard-header">
        <h2>Clinician Dashboard</h2>
        <button onClick={loadDashboard} className="refresh-btn">🔄 Refresh</button>
      </div>

      <div className="stat-grid">
        <div className="stat-card">
          <div className="stat-label">Total Patients</div>
          <div className="stat-value">{statistics?.total_patients ?? '-'}</div>
        </div>
        <div className="stat-card stat-card-warning">
          <div className="stat-label">High-Risk Patients</div>
          <div className="stat-value">{statistics?.high_risk_patients ?? '-'}</div>
        </div>
        <div className="stat-card stat-card-critical">
          <div className="stat-label">Critical Patients</div>
          <div className="stat-value">{statistics?.critical_patients ?? '-'}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Average Age</div>
          <div className="stat-value">{statistics?.avg_age ? statistics.avg_age.toFixed(1) : '-'}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Avg ER Visits (12mo)</div>
          <div className="stat-value">{clinical_metrics?.avg_er_visits ? clinical_metrics.avg_er_visits.toFixed(2) : '-'}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Avg Hospitalizations (12mo)</div>
          <div className="stat-value">{clinical_metrics?.avg_hospitalizations ? clinical_metrics.avg_hospitalizations.toFixed(2) : '-'}</div>
        </div>
      </div>

      <div className="dashboard-section">
        <h3>Risk Distribution</h3>
        <div className="badge-row">
          {statistics?.risk_distribution &&
            Object.entries(statistics.risk_distribution).map(([risk, count]) => (
              <span key={risk} className={`risk-badge ${risk}`}>{risk}: {count}</span>
            ))}
        </div>
      </div>

      <div className="dashboard-section">
        <h3>Exposure Analysis</h3>
        <div className="badge-row">
          <span className="exposure-badge">Daily: {exposure_analysis?.daily_exposure ?? 0}</span>
          <span className="exposure-badge">Weekly: {exposure_analysis?.weekly_exposure ?? 0}</span>
          <span className="exposure-badge">Occasional: {exposure_analysis?.occasional_exposure ?? 0}</span>
          <span className="exposure-badge">Home: {exposure_analysis?.home_exposure ?? 0}</span>
          <span className="exposure-badge">Car: {exposure_analysis?.car_exposure ?? 0}</span>
        </div>
      </div>

      <div className="dashboard-section">
        <h3>Top Active Problems</h3>
        <div className="badge-row">
          {top_conditions &&
            Object.entries(top_conditions).map(([condition, count]) => (
              <span key={condition} className="condition-badge">{condition}: {count}</span>
            ))}
        </div>
      </div>

      <div className="dashboard-section">
        <h3>High-Risk Patients ({highRiskPatients.length})</h3>
        <div className="patient-table-wrapper">
          <table className="patient-table">
            <thead>
              <tr>
                <th>MRN</th>
                <th>Age</th>
                <th>Risk</th>
                <th>Chief Complaint</th>
                <th>ER Visits</th>
              </tr>
            </thead>
            <tbody>
              {highRiskPatients.map((patient) => (
                <tr
                  key={patient.MRN}
                  className={patient.MRN === selectedMrn ? 'selected-row' : ''}
                  onClick={() => setSelectedMrn(patient.MRN)}
                >
                  <td>{patient.MRN}</td>
                  <td>{patient.Child_Age}</td>
                  <td><span className={`risk-badge ${patient.Risk_Stratification}`}>{patient.Risk_Stratification}</span></td>
                  <td>{patient.Chief_Complaint}</td>
                  <td>{patient.ER_Visits_12mo}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {selectedMrn && interventions && !interventions.error && (
        <div className="dashboard-section">
          <h3>Intervention Recommendations — {selectedMrn}</h3>
          <div className="intervention-grid">
            {Object.entries(interventions.recommendations || {}).map(([key, rec]) => (
              <div key={key} className="intervention-card">
                <div className="intervention-title">{key.replace(/_/g, ' ')}</div>
                <div className="intervention-priority">Priority: {rec.priority}</div>
                <ul>
                  {(rec.actions || rec.resources || []).map((item, i) => (
                    <li key={i}>{item}</li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default ClinicianDashboard;
