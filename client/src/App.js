import React, { useState, useEffect } from 'react';
import axios from 'axios';
import Sidebar from './components/Sidebar';
import DataEntry from './components/DataEntry';
import DataUpload from './components/DataUpload';
import ModelTraining from './components/ModelTraining';
import Predictions from './components/Predictions';
import DataVisualization from './components/DataVisualization';
import 'bootstrap/dist/css/bootstrap.min.css';

const API_BASE_URL = process.env.NODE_ENV === 'production' ? '' : 'http://localhost:5000';

function App() {
  const [currentPage, setCurrentPage] = useState('Data Entry');
  const [trainingData, setTrainingData] = useState([]);
  const [modelStatus, setModelStatus] = useState({ trained: false, trainingDataCount: 0 });
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(false);

  // API helper
  const api = axios.create({
    baseURL: `${API_BASE_URL}/api`,
  });

  // Fetch initial data
  useEffect(() => {
    fetchTrainingData();
    fetchModelStatus();
    fetchPredictions();
  }, []);

  const fetchTrainingData = async () => {
    try {
      const response = await api.get('/training-data');
      setTrainingData(response.data.data || []);
    } catch (error) {
      console.error('Error fetching training data:', error);
    }
  };

  const fetchModelStatus = async () => {
    try {
      const response = await api.get('/model-status');
      setModelStatus(response.data);
    } catch (error) {
      console.error('Error fetching model status:', error);
    }
  };

  const fetchPredictions = async () => {
    try {
      const response = await api.get('/predictions');
      setPredictions(response.data.predictions || []);
    } catch (error) {
      console.error('Error fetching predictions:', error);
    }
  };

  const addSequence = async (sequenceString) => {
    setLoading(true);
    try {
      const response = await api.post('/training-data', { sequence: sequenceString });
      if (response.data.success) {
        await fetchTrainingData();
        await fetchModelStatus();
        return { success: true, message: response.data.message };
      }
    } catch (error) {
      return { success: false, message: error.response?.data?.error || 'Error adding sequence' };
    } finally {
      setLoading(false);
    }
  };

  const uploadCsv = async (file) => {
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append('csvFile', file);
      
      const response = await api.post('/upload-csv', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      
      if (response.data.success) {
        await fetchTrainingData();
        await fetchModelStatus();
        return { success: true, message: response.data.message };
      }
    } catch (error) {
      return { success: false, message: error.response?.data?.error || 'Error uploading file' };
    } finally {
      setLoading(false);
    }
  };

  const trainModel = async () => {
    setLoading(true);
    try {
      const response = await api.post('/train-model');
      if (response.data.success) {
        await fetchModelStatus();
        return { success: true, message: response.data.message };
      }
    } catch (error) {
      return { success: false, message: error.response?.data?.error || 'Error training model' };
    } finally {
      setLoading(false);
    }
  };

  const generatePredictions = async (numPredictions = 5) => {
    setLoading(true);
    try {
      const response = await api.post('/predictions', { numPredictions });
      if (response.data.success) {
        await fetchPredictions();
        return { success: true, predictions: response.data.predictions };
      }
    } catch (error) {
      return { success: false, message: error.response?.data?.error || 'Error generating predictions' };
    } finally {
      setLoading(false);
    }
  };

  const clearAllData = async () => {
    setLoading(true);
    try {
      const response = await api.delete('/clear-data');
      if (response.data.success) {
        await fetchTrainingData();
        await fetchModelStatus();
        await fetchPredictions();
        return { success: true, message: response.data.message };
      }
    } catch (error) {
      return { success: false, message: 'Error clearing data' };
    } finally {
      setLoading(false);
    }
  };

  const renderCurrentPage = () => {
    const props = {
      trainingData,
      modelStatus,
      predictions,
      loading,
      addSequence,
      uploadCsv,
      trainModel,
      generatePredictions,
      clearAllData,
      api
    };

    switch (currentPage) {
      case 'Data Entry':
        return <DataEntry {...props} />;
      case 'Data Upload':
        return <DataUpload {...props} />;
      case 'Model Training':
        return <ModelTraining {...props} />;
      case 'Predictions':
        return <Predictions {...props} />;
      case 'Data Visualization':
        return <DataVisualization {...props} />;
      default:
        return <DataEntry {...props} />;
    }
  };

  return (
    <div className="App">
      <nav className="navbar navbar-expand-lg navbar-dark bg-dark">
        <div className="container-fluid">
          <span className="navbar-brand">🔢 7-Number Sequence ML Predictor</span>
          <span className="navbar-text">
            Advanced machine learning for sequence prediction
          </span>
        </div>
      </nav>
      
      <div className="container-fluid">
        <div className="row">
          <div className="col-md-3 col-lg-2 p-0">
            <Sidebar currentPage={currentPage} setCurrentPage={setCurrentPage} />
          </div>
          <div className="col-md-9 col-lg-10">
            <div className="main-content">
              {renderCurrentPage()}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;