import React, { useState, useEffect } from 'react';
import { indexEhrData, getVectorDbStats, searchEhr } from './api';

function EHRSync() {
  const [stats, setStats] = useState(null);
  const [isIndexing, setIsIndexing] = useState(false);
  const [indexResult, setIndexResult] = useState(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState(null);
  const [isSearching, setIsSearching] = useState(false);
  const [error, setError] = useState(null);

  const loadStats = async () => {
    try {
      const data = await getVectorDbStats();
      setStats(data);
    } catch (err) {
      console.error('Error loading vector DB stats:', err);
      setError('Could not load Pinecone stats. Is the backend running?');
    }
  };

  useEffect(() => {
    loadStats();
  }, []);

  const handleIndex = async () => {
    setIsIndexing(true);
    setIndexResult(null);
    setError(null);
    try {
      const result = await indexEhrData();
      setIndexResult(result);
      await loadStats();
    } catch (err) {
      console.error('Error indexing EHR data:', err);
      setError('Indexing failed. Check the backend logs.');
    } finally {
      setIsIndexing(false);
    }
  };

  const handleSearch = async (e) => {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    setIsSearching(true);
    setSearchResults(null);
    setError(null);
    try {
      const result = await searchEhr(searchQuery, 5);
      setSearchResults(result);
    } catch (err) {
      console.error('Error searching EHR data:', err);
      setError('Search failed. Check the backend logs.');
    } finally {
      setIsSearching(false);
    }
  };

  return (
    <div className="sync-container">
      <h2>EHR Sync</h2>

      {error && <p className="dashboard-error">{error}</p>}

      <div className="dashboard-section">
        <h3>Vector Database Status</h3>
        {stats ? (
          <div className="badge-row">
            <span className="exposure-badge">Index: {stats.index_name}</span>
            <span className="exposure-badge">Total Vectors: {stats.total_vector_count}</span>
            <span className="exposure-badge">Dimension: {stats.dimension}</span>
          </div>
        ) : (
          <p>Loading stats...</p>
        )}
        <button onClick={loadStats} className="refresh-btn">🔄 Refresh Stats</button>
      </div>

      <div className="dashboard-section">
        <h3>Index EHR Records</h3>
        <p>Push all patient records from the EHR CSV into the Pinecone vector index so search and chat can retrieve them.</p>
        <button onClick={handleIndex} disabled={isIndexing} className="index-btn">
          {isIndexing ? 'Indexing...' : 'Index EHR Data'}
        </button>
        {indexResult && (
          <p className="index-result">{indexResult.message}</p>
        )}
      </div>

      <div className="dashboard-section">
        <h3>Test Semantic Search</h3>
        <form onSubmit={handleSearch} className="mrn-input">
          <input
            type="text"
            placeholder="e.g. child with asthma and daily home smoke exposure"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="mrn-field"
          />
          <button type="submit" className="mrn-btn" disabled={isSearching}>
            {isSearching ? '...' : '🔍 Search'}
          </button>
        </form>

        {searchResults && (
          <div className="patient-table-wrapper">
            <p>{searchResults.count} result(s)</p>
            <table className="patient-table">
              <thead>
                <tr>
                  <th>MRN</th>
                  <th>Age</th>
                  <th>Risk</th>
                  <th>Chief Complaint</th>
                  <th>Similarity</th>
                </tr>
              </thead>
              <tbody>
                {searchResults.results.map((patient) => (
                  <tr key={patient.MRN}>
                    <td>{patient.MRN}</td>
                    <td>{patient.Child_Age}</td>
                    <td><span className={`risk-badge ${patient.Risk_Stratification}`}>{patient.Risk_Stratification}</span></td>
                    <td>{patient.Chief_Complaint}</td>
                    <td>{patient.similarity_score?.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

export default EHRSync;
