import React, { useMemo } from 'react';

const DataVisualization = ({ trainingData, predictions, modelStatus }) => {
  const analysisData = useMemo(() => {
    if (trainingData.length === 0) return null;

    // Calculate statistics for each position
    const positionStats = [];
    for (let pos = 0; pos < 7; pos++) {
      const values = trainingData.map(item => item.sequence[pos]);
      const sum = values.reduce((a, b) => a + b, 0);
      const mean = sum / values.length;
      const min = Math.min(...values);
      const max = Math.max(...values);
      const variance = values.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / values.length;
      const stdDev = Math.sqrt(variance);

      positionStats.push({
        position: pos + 1,
        mean: Math.round(mean * 100) / 100,
        min,
        max,
        stdDev: Math.round(stdDev * 100) / 100,
        range: max - min
      });
    }

    // Find most common numbers
    const allNumbers = trainingData.flatMap(item => item.sequence);
    const numberCounts = {};
    allNumbers.forEach(num => {
      numberCounts[num] = (numberCounts[num] || 0) + 1;
    });

    const mostCommon = Object.entries(numberCounts)
      .sort(([,a], [,b]) => b - a)
      .slice(0, 10)
      .map(([num, count]) => ({ number: parseInt(num), count }));

    return { positionStats, mostCommon, numberCounts };
  }, [trainingData]);

  const predictionAnalysis = useMemo(() => {
    if (predictions.length === 0) return null;

    const avgConfidence = predictions.reduce((sum, p) => sum + p.confidence, 0) / predictions.length;
    const recentPredictions = predictions.slice(-5);

    return { avgConfidence, recentPredictions };
  }, [predictions]);

  if (trainingData.length === 0) {
    return (
      <div>
        <h2 className="page-title">📈 Data Visualization</h2>
        <div className="card">
          <div className="card-body text-center py-5">
            <h4 className="text-muted">No Data to Visualize</h4>
            <p className="text-muted">
              Add training data first to see visualizations and analysis.
            </p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div>
      <h2 className="page-title">📈 Data Visualization</h2>
      
      <div className="row">
        <div className="col-lg-6">
          <div className="card">
            <div className="card-body">
              <h5 className="card-title">Position Statistics</h5>
              <div className="table-responsive">
                <table className="table table-striped">
                  <thead>
                    <tr>
                      <th>Position</th>
                      <th>Average</th>
                      <th>Min</th>
                      <th>Max</th>
                      <th>Std Dev</th>
                    </tr>
                  </thead>
                  <tbody>
                    {analysisData.positionStats.map((stat) => (
                      <tr key={stat.position}>
                        <td><strong>#{stat.position}</strong></td>
                        <td>{stat.mean}</td>
                        <td>{stat.min}</td>
                        <td>{stat.max}</td>
                        <td>{stat.stdDev}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>

        <div className="col-lg-6">
          <div className="card">
            <div className="card-body">
              <h5 className="card-title">Most Frequent Numbers</h5>
              <div className="row">
                {analysisData.mostCommon.slice(0, 9).map((item, index) => (
                  <div key={item.number} className="col-4 mb-3 text-center">
                    <div className="number-badge mb-1">{item.number}</div>
                    <small className="text-muted d-block">{item.count} times</small>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="row mt-4">
        <div className="col-lg-8">
          <div className="card">
            <div className="card-body">
              <h5 className="card-title">Position Ranges Visualization</h5>
              <div className="mb-3">
                {analysisData.positionStats.map((stat) => (
                  <div key={stat.position} className="mb-3">
                    <div className="d-flex justify-content-between align-items-center mb-1">
                      <span><strong>Position {stat.position}</strong></span>
                      <span className="text-muted">{stat.min} - {stat.max}</span>
                    </div>
                    <div className="progress" style={{ height: '25px' }}>
                      <div 
                        className="progress-bar" 
                        style={{ 
                          width: `${(stat.range / 51) * 100}%`,
                          backgroundColor: `hsl(${stat.position * 50}, 70%, 60%)`
                        }}
                      >
                        Range: {stat.range}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        <div className="col-lg-4">
          <div className="card">
            <div className="card-body">
              <h5 className="card-title">Dataset Overview</h5>
              <div className="stats-card mb-3">
                <h3>{trainingData.length}</h3>
                <p className="mb-0">Total Sequences</p>
              </div>
              
              <div className="stats-card mb-3">
                <h3>{trainingData.length * 7}</h3>
                <p className="mb-0">Total Numbers</p>
              </div>

              {modelStatus.trained && (
                <div className="alert alert-success">
                  <small>
                    <strong>Model Status:</strong> Trained<br />
                    <strong>Training Date:</strong> {new Date(modelStatus.model.trainingDate).toLocaleDateString()}
                  </small>
                </div>
              )}
            </div>
          </div>

          {predictionAnalysis && (
            <div className="card mt-3">
              <div className="card-body">
                <h5 className="card-title">Prediction Analysis</h5>
                <div className="stats-card mb-3">
                  <h3>{predictions.length}</h3>
                  <p className="mb-0">Total Predictions</p>
                </div>
                
                <div className="mb-3">
                  <small className="text-muted">Average Confidence:</small>
                  <div className="progress mt-1">
                    <div 
                      className="progress-bar bg-success"
                      style={{ width: `${predictionAnalysis.avgConfidence * 100}%` }}
                    >
                      {(predictionAnalysis.avgConfidence * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {trainingData.length > 0 && (
        <div className="card mt-4">
          <div className="card-body">
            <h5 className="card-title">Recent Training Data</h5>
            <div className="row">
              {trainingData.slice(-6).map((item) => (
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
          </div>
        </div>
      )}
    </div>
  );
};

export default DataVisualization;