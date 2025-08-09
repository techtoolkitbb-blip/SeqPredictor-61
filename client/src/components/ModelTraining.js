import React, { useState } from 'react';

const ModelTraining = ({ trainingData, modelStatus, trainModel, loading }) => {
  const [message, setMessage] = useState({ type: '', text: '' });

  const handleTraining = async () => {
    const result = await trainModel();
    setMessage({
      type: result.success ? 'success' : 'danger',
      text: result.message
    });
  };

  const canTrain = trainingData.length >= 2;

  return (
    <div>
      <h2 className="page-title">🤖 Model Training</h2>
      
      <div className="row">
        <div className="col-lg-8">
          <div className="card">
            <div className="card-body">
              <h5 className="card-title">Training Configuration</h5>
              
              <div className="alert alert-info">
                <h6>Model Information:</h6>
                <ul className="mb-0">
                  <li>Algorithm: Statistical Pattern Analysis</li>
                  <li>Input: 7-number sequences</li>
                  <li>Output: Predicted 7-number sequences</li>
                  <li>Minimum training data: 2 sequences</li>
                </ul>
              </div>

              <div className="mb-4">
                <h6>Training Data Status:</h6>
                <div className="progress mb-2">
                  <div 
                    className="progress-bar" 
                    role="progressbar" 
                    style={{ width: `${Math.min((trainingData.length / 10) * 100, 100)}%` }}
                  >
                    {trainingData.length} sequences
                  </div>
                </div>
                <small className="text-muted">
                  Recommended: 10+ sequences for better predictions
                </small>
              </div>

              {!canTrain && (
                <div className="alert alert-warning">
                  <strong>Insufficient data:</strong> You need at least 2 sequences to train the model.
                  Add more sequences in the Data Entry or Data Upload sections.
                </div>
              )}

              <button 
                className="btn btn-primary btn-lg"
                onClick={handleTraining}
                disabled={!canTrain || loading}
              >
                {loading ? (
                  <>
                    <span className="loading-spinner me-2"></span>
                    Training Model...
                  </>
                ) : (
                  'Train Model'
                )}
              </button>
            </div>
          </div>

          {modelStatus.model && (
            <div className="card mt-4">
              <div className="card-body">
                <h5 className="card-title">Model Analysis</h5>
                <div className="row">
                  {modelStatus.model.analysis.averageValues && (
                    <div className="col-md-6">
                      <h6>Average Values by Position:</h6>
                      <div className="d-flex flex-wrap">
                        {modelStatus.model.analysis.averageValues.map((avg, index) => (
                          <div key={index} className="text-center me-3 mb-2">
                            <div className="number-badge">{avg}</div>
                            <small className="d-block text-muted">Pos {index + 1}</small>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                  
                  {modelStatus.model.analysis.ranges && (
                    <div className="col-md-6">
                      <h6>Value Ranges by Position:</h6>
                      <div className="table-responsive">
                        <table className="table table-sm">
                          <thead>
                            <tr>
                              <th>Position</th>
                              <th>Min</th>
                              <th>Max</th>
                              <th>Range</th>
                            </tr>
                          </thead>
                          <tbody>
                            {modelStatus.model.analysis.ranges.map((range, index) => (
                              <tr key={index}>
                                <td>{index + 1}</td>
                                <td>{range.min}</td>
                                <td>{range.max}</td>
                                <td>{range.range}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>

        <div className="col-lg-4">
          <div className="card">
            <div className="card-body">
              <h5 className="card-title">Model Status</h5>
              
              <div className="text-center mb-3">
                <div className={`badge ${modelStatus.trained ? 'bg-success' : 'bg-secondary'} fs-6 p-3`}>
                  {modelStatus.trained ? '✓ Model Trained' : '○ Not Trained'}
                </div>
              </div>

              <div className="stats-card mb-3">
                <h4>{modelStatus.trainingDataCount}</h4>
                <p className="mb-0">Training Sequences</p>
              </div>

              {modelStatus.trained && modelStatus.model && (
                <div className="mt-3">
                  <small className="text-muted">
                    <strong>Training Date:</strong><br />
                    {new Date(modelStatus.model.trainingDate).toLocaleString()}
                  </small>
                </div>
              )}
            </div>
          </div>

          <div className="card mt-3">
            <div className="card-body">
              <h5 className="card-title">Next Steps</h5>
              <div className="d-flex flex-column gap-2">
                <div className={`alert ${modelStatus.trained ? 'alert-success' : 'alert-secondary'} py-2`}>
                  <small>
                    {modelStatus.trained ? 
                      '✓ Ready to generate predictions' : 
                      '○ Train model first'
                    }
                  </small>
                </div>
                <small className="text-muted">
                  After training, go to the Predictions section to generate sequence predictions.
                </small>
              </div>
            </div>
          </div>
        </div>
      </div>

      {message.text && (
        <div className={`alert alert-${message.type} mt-3`}>
          {message.text}
        </div>
      )}
    </div>
  );
};

export default ModelTraining;