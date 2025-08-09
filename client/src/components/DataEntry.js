import React, { useState } from 'react';

const DataEntry = ({ trainingData, addSequence, loading, clearAllData }) => {
  const [sequenceInput, setSequenceInput] = useState('');
  const [message, setMessage] = useState({ type: '', text: '' });

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!sequenceInput.trim()) {
      setMessage({ type: 'danger', text: 'Please enter a sequence' });
      return;
    }

    const result = await addSequence(sequenceInput);
    setMessage({
      type: result.success ? 'success' : 'danger',
      text: result.message
    });

    if (result.success) {
      setSequenceInput('');
    }
  };

  const handleClearData = async () => {
    if (window.confirm('Are you sure you want to clear all data? This cannot be undone.')) {
      const result = await clearAllData();
      setMessage({
        type: result.success ? 'success' : 'danger',
        text: result.message
      });
    }
  };

  return (
    <div>
      <h2 className="page-title">📝 Data Entry</h2>
      
      <div className="row">
        <div className="col-lg-6">
          <div className="card">
            <div className="card-body">
              <h5 className="card-title">Add Training Sequence</h5>
              <form onSubmit={handleSubmit}>
                <div className="mb-3">
                  <label className="form-label">
                    Enter 7 numbers (comma, space, or semicolon separated):
                  </label>
                  <input
                    type="text"
                    className="form-control"
                    value={sequenceInput}
                    onChange={(e) => setSequenceInput(e.target.value)}
                    placeholder="e.g., 5, 12, 23, 35, 42, 8, 19"
                    disabled={loading}
                  />
                  <div className="form-text">
                    Enter exactly 7 numbers between 1 and 52
                  </div>
                </div>
                <button 
                  type="submit" 
                  className="btn btn-primary"
                  disabled={loading}
                >
                  {loading ? (
                    <>
                      <span className="loading-spinner me-2"></span>
                      Adding...
                    </>
                  ) : (
                    'Add Sequence'
                  )}
                </button>
              </form>
            </div>
          </div>
        </div>

        <div className="col-lg-6">
          <div className="card">
            <div className="card-body">
              <h5 className="card-title">Training Data Statistics</h5>
              <div className="stats-card">
                <h3>{trainingData.length}</h3>
                <p className="mb-0">Total Sequences</p>
              </div>
              {trainingData.length > 0 && (
                <button 
                  className="btn btn-danger mt-3"
                  onClick={handleClearData}
                  disabled={loading}
                >
                  Clear All Data
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {message.text && (
        <div className={`alert alert-${message.type} mt-3`}>
          {message.text}
        </div>
      )}

      {trainingData.length > 0 && (
        <div className="card mt-4">
          <div className="card-body">
            <h5 className="card-title">Recent Training Data</h5>
            <div className="row">
              {trainingData.slice(-6).reverse().map((item, index) => (
                <div key={item.id} className="col-md-6 col-lg-4 mb-3">
                  <div className="sequence-display">
                    <div className="d-flex flex-wrap justify-content-center">
                      {item.sequence.map((num, i) => (
                        <span key={i} className="number-badge me-1 mb-1">
                          {num}
                        </span>
                      ))}
                    </div>
                    <small className="d-block mt-2 opacity-75">
                      {new Date(item.timestamp).toLocaleString()}
                    </small>
                  </div>
                </div>
              ))}
            </div>
            {trainingData.length > 6 && (
              <p className="text-muted mt-2">
                Showing 6 most recent sequences out of {trainingData.length} total
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

export default DataEntry;