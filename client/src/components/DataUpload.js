import React, { useState } from 'react';

const DataUpload = ({ trainingData, uploadCsv, loading }) => {
  const [selectedFile, setSelectedFile] = useState(null);
  const [message, setMessage] = useState({ type: '', text: '' });

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      if (file.type === 'text/csv' || file.name.endsWith('.csv')) {
        setSelectedFile(file);
        setMessage({ type: '', text: '' });
      } else {
        setMessage({ type: 'danger', text: 'Please select a CSV file' });
        setSelectedFile(null);
      }
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) {
      setMessage({ type: 'danger', text: 'Please select a file first' });
      return;
    }

    const result = await uploadCsv(selectedFile);
    setMessage({
      type: result.success ? 'success' : 'danger',
      text: result.message
    });

    if (result.success) {
      setSelectedFile(null);
      // Reset file input
      const fileInput = document.getElementById('csvFile');
      if (fileInput) fileInput.value = '';
    }
  };

  return (
    <div>
      <h2 className="page-title">📁 Data Upload</h2>
      
      <div className="row">
        <div className="col-lg-8">
          <div className="card">
            <div className="card-body">
              <h5 className="card-title">Upload CSV File</h5>
              <p className="text-muted">
                Upload a CSV file containing 7-number sequences. Each row should contain exactly 7 numbers.
              </p>
              
              <div className="mb-3">
                <label htmlFor="csvFile" className="form-label">
                  Select CSV File:
                </label>
                <input
                  type="file"
                  className="form-control"
                  id="csvFile"
                  accept=".csv"
                  onChange={handleFileSelect}
                  disabled={loading}
                />
              </div>

              {selectedFile && (
                <div className="alert alert-info">
                  <strong>Selected file:</strong> {selectedFile.name} ({(selectedFile.size / 1024).toFixed(2)} KB)
                </div>
              )}

              <button 
                className="btn btn-primary"
                onClick={handleUpload}
                disabled={!selectedFile || loading}
              >
                {loading ? (
                  <>
                    <span className="loading-spinner me-2"></span>
                    Uploading...
                  </>
                ) : (
                  'Upload CSV'
                )}
              </button>
            </div>
          </div>

          <div className="card mt-4">
            <div className="card-body">
              <h5 className="card-title">CSV Format Guidelines</h5>
              <div className="alert alert-light">
                <h6>Supported formats:</h6>
                <ul className="mb-0">
                  <li><strong>7 columns:</strong> Each column represents one number in the sequence</li>
                  <li><strong>1 column:</strong> All 7 numbers in one column, separated by commas, spaces, or semicolons</li>
                </ul>
              </div>
              
              <div className="mt-3">
                <h6>Example CSV content:</h6>
                <pre className="bg-light p-3 rounded">
{`5,12,23,35,42,8,19
1,15,27,33,45,11,22
7,14,28,31,44,9,25`}
                </pre>
              </div>
            </div>
          </div>
        </div>

        <div className="col-lg-4">
          <div className="card">
            <div className="card-body">
              <h5 className="card-title">Current Data Status</h5>
              <div className="stats-card">
                <h3>{trainingData.length}</h3>
                <p className="mb-0">Total Sequences</p>
              </div>
              <div className="mt-3">
                <small className="text-muted">
                  Upload CSV files to quickly add multiple training sequences to your dataset.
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

export default DataUpload;