import React, { useState } from 'react';

const Predictions = ({ modelStatus, predictions, generatePredictions, loading }) => {
  const [numPredictions, setNumPredictions] = useState(5);
  const [message, setMessage] = useState({ type: '', text: '' });

  const handleGeneratePredictions = async () => {
    const result = await generatePredictions(numPredictions);
    if (result.success) {
      setMessage({
        type: 'success',
        text: `Generated ${result.predictions.length} new predictions!`
      });
    } else {
      setMessage({
        type: 'danger',
        text: result.message
      });
    }
  };

  const canPredict = modelStatus.trained;

  return (
    <div>
      <h2 className="page-title">🔮 Predictions</h2>
      
      <div className="row">
        <div className="col-lg-4">
          <div className="card">
            <div className="card-body">
              <h5 className="card-title">Generate Predictions</h5>
              
              {!canPredict && (
                <div className="alert alert-warning">
                  <strong>Model not trained:</strong> Please train the model first in the Model Training section.
                </div>
              )}

              {canPredict && (
                <>
                  <div className="mb-3">
                    <label className="form-label">Number of predictions:</label>
                    <select 
                      className="form-select"
                      value={numPredictions}
                      onChange={(e) => setNumPredictions(parseInt(e.target.value))}
                      disabled={loading}
                    >
                      <option value={1}>1 prediction</option>
                      <option value={3}>3 predictions</option>
                      <option value={5}>5 predictions</option>
                      <option value={10}>10 predictions</option>
                    </select>
                  </div>

                  <button 
                    className="btn btn-primary btn-lg w-100"
                    onClick={handleGeneratePredictions}
                    disabled={loading}
                  >
                    {loading ? (
                      <>
                        <span className="loading-spinner me-2"></span>
                        Generating...
                      </>
                    ) : (
                      'Generate Predictions'
                    )}
                  </button>
                </>
              )}
            </div>
          </div>

          <div className="card mt-3">
            <div className="card-body">
              <h5 className="card-title">Prediction Stats</h5>
              <div className="stats-card">
                <h3>{predictions.length}</h3>
                <p className="mb-0">Total Predictions</p>
              </div>
            </div>
          </div>
        </div>

        <div className="col-lg-8">
          {message.text && (
            <div className={`alert alert-${message.type} mb-3`}>
              {message.text}
            </div>
          )}

          {predictions.length > 0 ? (
            <div>
              <h5>Generated Predictions</h5>
              <div className="row">
                {predictions.slice().reverse().map((prediction, index) => (
                  <div key={prediction.id} className="col-md-6 col-lg-4 mb-3">
                    <div className="prediction-card">
                      <div className="d-flex justify-content-between align-items-center mb-2">
                        <h6 className="mb-0">Prediction #{predictions.length - index}</h6>
                        <small className="opacity-75">
                          {new Date(prediction.timestamp).toLocaleTimeString()}
                        </small>
                      </div>
                      
                      <div className="d-flex flex-wrap justify-content-center mb-2">
                        {prediction.sequence.map((num, i) => (
                          <span key={i} className="number-badge me-1 mb-1" style={{backgroundColor: 'rgba(255,255,255,0.3)'}}>
                            {num}
                          </span>
                        ))}
                      </div>
                      
                      <div className="text-center">
                        <small>Confidence: {(prediction.confidence * 100).toFixed(1)}%</small>
                        <div className="confidence-bar">
                          <div 
                            className="confidence-fill"
                            style={{ width: `${prediction.confidence * 100}%` }}
                          ></div>
                        </div>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="card">
              <div className="card-body text-center">
                <div className="py-5">
                  <h4 className="text-muted">No Predictions Yet</h4>
                  <p className="text-muted">
                    {canPredict ? 
                      'Generate your first prediction using the controls on the left.' :
                      'Train your model first, then return here to generate predictions.'
                    }
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default Predictions;