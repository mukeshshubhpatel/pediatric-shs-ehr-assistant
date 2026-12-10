import React, { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import { sendParentMessage, sendClinicianQuery } from './api';

function Chatbot({ patientMRN, setPatientMRN }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [mrnInput, setMrnInput] = useState(patientMRN || '');
  const [isClinician, setIsClinician] = useState(false);
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  useEffect(() => {
    if (patientMRN) {
      setMrnInput(patientMRN);
    }
  }, [patientMRN]);

  const handleSendMessage = async () => {
    if (!input.trim() || isLoading) return;

    const userMessage = {
      id: Date.now(),
      text: input,
      sender: 'user',
      timestamp: new Date()
    };

    setMessages(prev => [...prev, userMessage]);
    setInput('');
    setIsLoading(true);

    try {
      let response;
      
      if (isClinician && mrnInput) {
        // Clinician mode - send query with MRN
        response = await sendClinicianQuery(mrnInput, input);
        
        const botMessage = {
          id: Date.now(),
          text: response.clinical_output?.clinical_summary || response.error || 'No data found',
          sender: 'bot',
          timestamp: new Date(),
          isClinician: true,
          data: response
        };
        setMessages(prev => [...prev, botMessage]);
        
      } else {
        // Parent mode - send chat message, including prior parent-mode turns as history
        // so follow-ups like "shorter" or "in paragraphs" can refer back to them.
        const history = messages
          .filter((m) => !m.isClinician)
          .map((m) => ({ role: m.sender === 'user' ? 'user' : 'assistant', content: m.text }));
        response = await sendParentMessage(input, mrnInput || null, history);
        
        const botMessage = {
          id: Date.now(),
          text: response.response || 'I apologize, but I could not process your request.',
          sender: 'bot',
          timestamp: new Date(),
          riskLevel: response.risk_level,
          hasAlert: response.requires_immediate_action,
          alert: response.alert,
          riskPrediction: response.risk_prediction,
          similarCases: response.similar_cases
        };
        setMessages(prev => [...prev, botMessage]);
      }
      
    } catch (error) {
      console.error('Error sending message:', error);
      const errorMessage = {
        id: Date.now(),
        text: 'Sorry, I encountered an error. Please try again.',
        sender: 'bot',
        timestamp: new Date(),
        isError: true
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  const handleMRNSubmit = (e) => {
    e.preventDefault();
    if (mrnInput.trim()) {
      setPatientMRN(mrnInput.trim());
    }
  };

  return (
    <div className="chatbot-container">
      <div className="chat-controls">
        <div className="mode-toggle">
          <button 
            className={`mode-btn ${!isClinician ? 'active' : ''}`}
            onClick={() => setIsClinician(false)}
          >
            👨‍👩‍👦 Parent Mode
          </button>
          <button 
            className={`mode-btn ${isClinician ? 'active' : ''}`}
            onClick={() => setIsClinician(true)}
          >
            🏥 Clinician Mode
          </button>
        </div>
        
        <form onSubmit={handleMRNSubmit} className="mrn-input">
          <input
            type="text"
            placeholder="Enter Patient MRN (optional)"
            value={mrnInput}
            onChange={(e) => setMrnInput(e.target.value)}
            className="mrn-field"
          />
          <button type="submit" className="mrn-btn">🔍 Load</button>
        </form>
      </div>

      <div className="chat-messages">
        {messages.length === 0 && (
          <div className="welcome-message">
            <h3>Welcome to the SHS Health Assistant</h3>
            <p>
              {isClinician 
                ? 'Enter a patient MRN and ask for clinical summaries, risk assessments, or care plans.'
                : 'Ask about secondhand smoke exposure, child health concerns, or how to create a smoke-free environment.'}
            </p>
            {!isClinician && (
              <div className="suggestions">
                <button className="suggestion-chip" onClick={() => setInput('My child has a cough and we live with a smoker.')}>
                  My child has a cough...
                </button>
                <button className="suggestion-chip" onClick={() => setInput('How can I protect my child from secondhand smoke?')}>
                  How to protect my child?
                </button>
                <button className="suggestion-chip" onClick={() => setInput('What are the health risks of SHS for children?')}>
                  Health risks of SHS
                </button>
              </div>
            )}
            {isClinician && (
              <div className="suggestions">
                <button className="suggestion-chip" onClick={() => setInput('summary')}>
                  Get Summary
                </button>
                <button className="suggestion-chip" onClick={() => setInput('care_plan')}>
                  Generate Care Plan
                </button>
                <button className="suggestion-chip" onClick={() => setInput('risk')}>
                  Check Risk Level
                </button>
              </div>
            )}
          </div>
        )}
        
        {messages.map((msg) => (
          <div key={msg.id} className={`message ${msg.sender}`}>
            <div className="message-sender">
              {msg.sender === 'user' ? '👤 You' : '🤖 Assistant'}
            </div>
            <div className="message-content">
              {msg.sender === 'bot' ? (
                <div className="markdown-body">
                  <ReactMarkdown>{msg.text}</ReactMarkdown>
                </div>
              ) : (
                msg.text
              )}
              {msg.isClinician && msg.data?.patient_data && (
                <div className="clinician-data">
                  <div className="data-section">
                    <strong>📋 Patient:</strong> {msg.data.patient_data.MRN} | 
                    Age: {msg.data.patient_data.Child_Age} | 
                    Risk: <span className={`risk-badge ${msg.data.patient_data.Risk_Stratification}`}>
                      {msg.data.patient_data.Risk_Stratification}
                    </span>
                  </div>
                  {msg.data.risk_prediction && (
                    <div className="data-section">
                      <strong>📊 Risk Prediction:</strong> {msg.data.risk_prediction.predicted_risk} 
                      (Confidence: {(msg.data.risk_prediction.confidence * 100).toFixed(1)}%)
                    </div>
                  )}
                </div>
              )}
              {msg.hasAlert && (
                <div className="alert-box">
                  ⚠️ <strong>URGENT ALERT</strong>
                  <div className="alert-content">{msg.alert}</div>
                </div>
              )}
              {msg.riskPrediction && (
                <div className="prediction-box">
                  <div className="prediction-header">🎯 Risk Prediction</div>
                  <div className="prediction-level">
                    Level: <span className={`risk-badge ${msg.riskPrediction.level}`}>
                      {msg.riskPrediction.level}
                    </span>
                  </div>
                  <div className="prediction-factors">
                    <strong>Key Factors:</strong>
                    <ul>
                      {msg.riskPrediction.factors.map((factor, i) => (
                        <li key={i}>{factor}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              )}
            </div>
            <div className="message-time">
              {msg.timestamp.toLocaleTimeString()}
            </div>
          </div>
        ))}
        
        {isLoading && (
          <div className="message bot">
            <div className="message-sender">🤖 Assistant</div>
            <div className="message-content typing-indicator">
              <span>•</span><span>•</span><span>•</span>
            </div>
          </div>
        )}
        
        <div ref={messagesEndRef} />
      </div>

      <div className="chat-input">
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyPress={handleKeyPress}
          placeholder={isClinician ? "Enter query (e.g., 'summary', 'care_plan', or ask specific question)" : "Ask about your child's health..."}
          rows="2"
          className="chat-textarea"
          disabled={isClinician && !mrnInput}
        />
        <button 
          onClick={handleSendMessage} 
          className="send-btn"
          disabled={isLoading || (!input.trim()) || (isClinician && !mrnInput)}
        >
          {isLoading ? '...' : '➤'}
        </button>
      </div>
      
      {isClinician && !mrnInput && (
        <div className="warning-message">
          ⚠️ Please enter a valid Patient MRN in the field above to use Clinician Mode.
        </div>
      )}
    </div>
  );
}

export default Chatbot;