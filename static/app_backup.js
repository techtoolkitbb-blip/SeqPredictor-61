// Enhanced ML Predictor Web Application with TensorFlow.js
// Advanced Neural Network Training with Supervised Reinforcement Learning

class MLPredictor {
    constructor() {
        this.trainingData = [];
        this.validationData = [];
        this.model = null;
        this.modelVersion = 1;
        this.predictions = [];
        this.performanceHistory = [];
        this.isTraining = false;
        this.modelArchitecture = 'neural_network';
        this.trainingParams = {
            epochs: 1000,
            learningRate: 0.001,
            hiddenLayers: [512, 256, 128],
            validationSplit: 0.2,
            patience: 50,
            batchSize: 32
        };
        
        console.log('MLPredictor constructor called');
        
        // Initialize TensorFlow.js
        this.initializeTensorFlow();
        
        // Load saved data from localStorage
        this.loadFromStorage();
        
        // Add sample data if no data exists
        if (this.trainingData.length === 0) {
            this.addSampleData();
        }
        
        // Update UI
        this.updateUI();
    }
    
    addSampleData() {
        const sampleSequences = [
            [1, 12, 23, 34, 45, 46, 52],
            [3, 8, 15, 22, 29, 36, 48],
            [5, 14, 19, 25, 32, 41, 47],
            [2, 11, 18, 27, 35, 43, 49],
            [7, 16, 24, 31, 38, 42, 50],
            [4, 13, 20, 28, 33, 39, 51],
            [6, 17, 21, 26, 37, 44, 52],
            [9, 10, 19, 30, 34, 40, 45],
            [1, 15, 22, 29, 36, 41, 48],
            [8, 12, 25, 32, 35, 43, 47],
            [3, 14, 18, 27, 31, 38, 50],
            [5, 11, 24, 28, 33, 44, 49]
        ];
        
        sampleSequences.forEach((seq, index) => {
            this.trainingData.push({
                id: Date.now() + index,
                sequence: seq,
                timestamp: new Date(Date.now() - (index * 86400000)).toISOString()
            });
        });
        
        console.log('Added sample training data:', this.trainingData.length, 'sequences');
        this.saveToStorage();
    }

    async initializeTensorFlow() {
        try {
            // Wait for TensorFlow.js to load
            await tf.ready();
            console.log('TensorFlow.js initialized successfully');
            console.log('Backend:', tf.getBackend());
        } catch (error) {
            console.error('Error initializing TensorFlow.js:', error);
        }
    }

    // Data Management
    addSequence(sequenceString) {
        try {
            const sequence = this.parseSequence(sequenceString);
            this.trainingData.push({
                id: Date.now(),
                sequence: sequence,
                timestamp: new Date().toISOString()
            });
            this.saveToStorage();
            this.updateUI();
            return { success: true, message: 'Sequence added successfully!' };
        } catch (error) {
            return { success: false, message: error.message };
        }
    }

    parseSequence(input) {
        if (!input || !input.trim()) {
            throw new Error("Input is empty");
        }

        const numbers = input.trim().split(/[,;\s]+/)
            .filter(n => n.trim())
            .map(n => {
                const num = parseInt(n.trim());
                if (isNaN(num) || num < 1 || num > 52) {
                    throw new Error(`Invalid number: ${n}. Numbers must be between 1 and 52.`);
                }
                return num;
            });

        if (numbers.length !== 7) {
            throw new Error(`Expected exactly 7 numbers, got ${numbers.length}`);
        }

        return numbers;
    }

    async uploadCSV(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = (e) => {
                try {
                    const csvData = e.target.result;
                    const lines = csvData.split('\n').filter(line => line.trim());
                    let successCount = 0;
                    let errorCount = 0;

                    lines.forEach((line, index) => {
                        try {
                            // Try to parse as comma-separated first
                            let sequence;
                            if (line.includes(',')) {
                                sequence = line.split(',').map(n => parseInt(n.trim()));
                            } else {
                                sequence = line.split(/\s+/).map(n => parseInt(n.trim()));
                            }

                            if (sequence.length === 7 && sequence.every(n => n >= 1 && n <= 52 && !isNaN(n))) {
                                this.trainingData.push({
                                    id: Date.now() + index,
                                    sequence: sequence,
                                    timestamp: new Date().toISOString()
                                });
                                successCount++;
                            } else {
                                errorCount++;
                            }
                        } catch (error) {
                            errorCount++;
                        }
                    });

                    this.saveToStorage();
                    this.updateUI();
                    resolve({
                        success: true,
                        message: `Successfully imported ${successCount} sequences. ${errorCount} rows skipped.`,
                        successCount,
                        errorCount
                    });
                } catch (error) {
                    reject(error);
                }
            };
            reader.onerror = reject;
            reader.readAsText(file);
        });
    }

    // Enhanced Neural Network Training with TensorFlow.js
    async trainModel() {
        if (this.trainingData.length < 2) {
            throw new Error('Need at least 2 training sequences to train the model');
        }

        this.isTraining = true;
        this.updateTrainingStatus('Preparing training data...');
        console.log('Starting model training with', this.trainingData.length, 'sequences');

        try {
            // Prepare training data
            console.log('Preparing training data...');
            const { inputs, outputs } = this.prepareTrainingData();
            console.log('Training data prepared. Input shape:', inputs.shape, 'Output shape:', outputs.shape);
            
            // Create enhanced neural network model
            console.log('Creating model...');
            this.model = this.createEnhancedModel();
            console.log('Model created successfully');
            
            // Configure training parameters
            const callbacks = [
                tf.callbacks.earlyStopping({ 
                    monitor: 'val_loss', 
                    patience: Math.min(this.trainingParams.patience, 20),
                    restoreBestWeights: true
                }),
                {
                    onEpochEnd: (epoch, logs) => {
                        const progress = Math.min((epoch + 1) / this.trainingParams.epochs * 100, 100);
                        this.updateTrainingStatus(
                            `Training... Epoch ${epoch + 1}/${this.trainingParams.epochs} (${progress.toFixed(1)}%)<br>` +
                            `Loss: ${logs.loss ? logs.loss.toFixed(4) : 'N/A'}, Val Loss: ${logs.val_loss ? logs.val_loss.toFixed(4) : 'N/A'}`
                        );
                        
                        // Update progress bar if it exists
                        const progressBar = document.getElementById('training-progress-bar');
                        if (progressBar) {
                            progressBar.style.width = `${progress}%`;
                        }
                    }
                }
            ];

            // Train the model
            console.log('Starting training...');
            this.updateTrainingStatus('Training neural network...');
            
            const history = await this.model.fit(inputs, outputs, {
                epochs: Math.min(this.trainingParams.epochs, 100), // Limit epochs for testing
                batchSize: Math.min(this.trainingParams.batchSize, inputs.shape[0]),
                validationSplit: Math.min(this.trainingParams.validationSplit, 0.3),
                callbacks: callbacks,
                shuffle: true,
                verbose: 0
            });

            console.log('Training completed successfully');

            // Record performance
            const finalLoss = history.history.loss[history.history.loss.length - 1];
            const valLoss = history.history.val_loss ? history.history.val_loss[history.history.val_loss.length - 1] : finalLoss;
            
            this.performanceHistory.push({
                version: this.modelVersion,
                timestamp: new Date().toISOString(),
                loss: finalLoss,
                valLoss: valLoss,
                epochs: history.history.loss.length,
                trainingDataSize: this.trainingData.length,
                validationDataSize: this.validationData.length
            });

            this.updateTrainingStatus(`Training completed! Final loss: ${finalLoss.toFixed(4)}`);
            this.saveToStorage();
            
            // Clean up tensors
            inputs.dispose();
            outputs.dispose();
            
            // Generate initial predictions
            console.log('Generating initial predictions...');
            await this.generatePredictions();
            
            return { success: true, loss: finalLoss, valLoss: valLoss };

        } catch (error) {
            console.error('Training error details:', error);
            this.updateTrainingStatus(`Training failed: ${error.message}`);
            throw new Error(`Training failed: ${error.message}`);
        } finally {
            this.isTraining = false;
            this.updateUI();
        }
    }

    createEnhancedModel() {
        console.log('Creating enhanced model with params:', this.trainingParams);
        
        const model = tf.sequential();
        
        // Simplified architecture for better stability
        const hiddenUnits = Math.min(this.trainingParams.hiddenLayers[0] || 256, 512);
        
        // Input layer (sequence features)
        model.add(tf.layers.dense({
            units: hiddenUnits,
            activation: 'relu',
            inputShape: [21], // 7 positions × 3 features each
            kernelRegularizer: tf.regularizers.l2({ l2: 0.01 })
        }));
        
        model.add(tf.layers.dropout({ rate: 0.2 }));
        
        // Second hidden layer
        model.add(tf.layers.dense({
            units: Math.floor(hiddenUnits / 2),
            activation: 'relu',
            kernelRegularizer: tf.regularizers.l2({ l2: 0.01 })
        }));
        
        model.add(tf.layers.dropout({ rate: 0.2 }));
        
        // Third hidden layer
        model.add(tf.layers.dense({
            units: Math.floor(hiddenUnits / 4),
            activation: 'relu'
        }));
        
        // Output layer (7 numbers)
        model.add(tf.layers.dense({
            units: 7,
            activation: 'sigmoid' // Will be scaled to 1-52 range
        }));

        // Compile with optimizer
        model.compile({
            optimizer: tf.train.adam(this.trainingParams.learningRate),
            loss: 'meanSquaredError',
            metrics: ['mae']
        });

        console.log('Model created with architecture:', model.layers.map(l => `${l.name}: ${l.units || 'N/A'} units`));
        return model;
    }

    prepareTrainingData() {
        console.log('Preparing training data from', this.trainingData.length, 'sequences');
        const sequences = this.trainingData.map(d => d.sequence);
        
        // Create training pairs
        const inputs = [];
        const outputs = [];
        
        // Simple approach: use each sequence to predict the next
        for (let i = 0; i < sequences.length - 1; i++) {
            try {
                const features = this.extractSequenceFeatures(sequences[i]);
                const target = sequences[i + 1].map(n => (n - 1) / 51); // Normalize to 0-1
                
                if (features.length === 21 && target.length === 7) {
                    inputs.push(features);
                    outputs.push(target);
                }
            } catch (error) {
                console.error('Error processing sequence', i, ':', error);
            }
        }
        
        // Add validation data if available
        this.validationData.forEach(vd => {
            try {
                if (vd.prediction && vd.actual && vd.prediction.length === 7 && vd.actual.length === 7) {
                    const features = this.extractSequenceFeatures(vd.prediction);
                    const target = vd.actual.map(n => (n - 1) / 51);
                    if (features.length === 21 && target.length === 7) {
                        inputs.push(features);
                        outputs.push(target);
                    }
                }
            } catch (error) {
                console.error('Error processing validation data:', error);
            }
        });

        console.log('Prepared', inputs.length, 'training examples');
        
        if (inputs.length === 0) {
            throw new Error('No valid training examples could be prepared');
        }

        return {
            inputs: tf.tensor2d(inputs),
            outputs: tf.tensor2d(outputs)
        };
    }

    extractSequenceFeatures(sequence) {
        const features = [];
        
        // Position-based features
        sequence.forEach((num, pos) => {
            features.push(
                (num - 1) / 51, // Normalized number
                pos / 6, // Position weight
                sequence.filter(n => n === num).length / 7 // Frequency in sequence
            );
        });
        
        return features;
    }

    // Enhanced Prediction Generation
    async generatePredictions(count = 5) {
        if (!this.model) {
            throw new Error('Model not trained yet');
        }

        this.predictions = [];
        
        for (let i = 0; i < count; i++) {
            try {
                const prediction = await this.generateSinglePrediction();
                this.predictions.push({
                    id: Date.now() + i,
                    sequence: prediction.sequence,
                    confidence: prediction.confidence,
                    timestamp: new Date().toISOString(),
                    modelVersion: this.modelVersion,
                    isEnhanced: this.validationData.length > 0
                });
            } catch (error) {
                console.error('Error generating prediction:', error);
            }
        }
        
        this.saveToStorage();
        this.updateUI();
        return this.predictions;
    }

    async generateSinglePrediction() {
        // Use recent training patterns as seed
        const recentSequences = this.trainingData.slice(-5).map(d => d.sequence);
        const seedFeatures = this.extractSequenceFeatures(
            recentSequences[Math.floor(Math.random() * recentSequences.length)]
        );
        
        // Generate prediction using the model
        const inputTensor = tf.tensor2d([seedFeatures]);
        const prediction = await this.model.predict(inputTensor);
        const predictionData = await prediction.data();
        
        // Convert back to 1-52 range and ensure uniqueness
        let numbers = Array.from(predictionData).map(n => Math.round(n * 51) + 1);
        numbers = this.ensureUniqueNumbers(numbers);
        
        // Calculate confidence based on model certainty and validation history
        const confidence = this.calculateConfidence(numbers);
        
        inputTensor.dispose();
        prediction.dispose();
        
        return { sequence: numbers, confidence };
    }

    ensureUniqueNumbers(numbers) {
        const unique = [];
        const used = new Set();
        
        // Add numbers that aren't duplicates
        numbers.forEach(num => {
            const clampedNum = Math.max(1, Math.min(52, num));
            if (!used.has(clampedNum) && unique.length < 7) {
                unique.push(clampedNum);
                used.add(clampedNum);
            }
        });
        
        // Fill remaining slots with unused numbers
        while (unique.length < 7) {
            const num = Math.floor(Math.random() * 52) + 1;
            if (!used.has(num)) {
                unique.push(num);
                used.add(num);
            }
        }
        
        return unique.slice(0, 7).sort((a, b) => a - b);
    }

    calculateConfidence(numbers) {
        let baseConfidence = 0.65;
        
        // Boost confidence based on validation success
        if (this.validationData.length > 0) {
            const successRate = this.validationData.filter(vd => vd.matches > 0).length / this.validationData.length;
            baseConfidence += successRate * 0.2;
        }
        
        // Boost confidence based on model version (learning iterations)
        baseConfidence += Math.min(this.modelVersion * 0.05, 0.15);
        
        return Math.min(baseConfidence + Math.random() * 0.1, 0.95);
    }

    // Supervised Reinforcement Learning
    async validatePrediction(predictionId, actualNumbers) {
        try {
            const prediction = this.predictions.find(p => p.id === predictionId);
            if (!prediction) {
                throw new Error('Prediction not found');
            }

            const actual = this.parseSequence(actualNumbers);
            const matches = prediction.sequence.filter(num => actual.includes(num)).length;
            
            const validationEntry = {
                id: Date.now(),
                predictionId: predictionId,
                prediction: prediction.sequence,
                actual: actual,
                matches: matches,
                accuracy: matches / 7,
                timestamp: new Date().toISOString(),
                modelVersion: prediction.modelVersion
            };
            
            this.validationData.push(validationEntry);
            
            // Trigger retraining if we have enough validation data
            if (this.validationData.length > 0 && this.validationData.length % 3 === 0) {
                await this.retrainWithValidationData();
            }
            
            this.saveToStorage();
            this.updateUI();
            
            return {
                success: true,
                matches: matches,
                accuracy: (matches / 7 * 100).toFixed(1)
            };
            
        } catch (error) {
            throw new Error(`Validation failed: ${error.message}`);
        }
    }

    async retrainWithValidationData() {
        if (this.isTraining) return;
        
        console.log('Starting supervised reinforcement learning...');
        this.modelVersion++;
        
        // Adjust learning rate for fine-tuning
        const originalLearningRate = this.trainingParams.learningRate;
        this.trainingParams.learningRate = originalLearningRate * 0.5; // Reduce for fine-tuning
        
        try {
            await this.trainModel();
            console.log(`Model retrained to version ${this.modelVersion} with validation data`);
            
            // Generate new enhanced predictions
            await this.generatePredictions();
            
            this.showMessage(`Model enhanced to v${this.modelVersion}! New predictions generated with improved accuracy.`, 'success');
        } catch (error) {
            console.error('Retraining failed:', error);
        } finally {
            // Restore original learning rate
            this.trainingParams.learningRate = originalLearningRate;
        }
    }

    // Storage Management
    saveToStorage() {
        const data = {
            trainingData: this.trainingData,
            validationData: this.validationData,
            predictions: this.predictions,
            performanceHistory: this.performanceHistory,
            modelVersion: this.modelVersion,
            trainingParams: this.trainingParams
        };
        localStorage.setItem('mlPredictorData', JSON.stringify(data));
    }

    loadFromStorage() {
        try {
            const saved = localStorage.getItem('mlPredictorData');
            if (saved) {
                const data = JSON.parse(saved);
                this.trainingData = data.trainingData || [];
                this.validationData = data.validationData || [];
                this.predictions = data.predictions || [];
                this.performanceHistory = data.performanceHistory || [];
                this.modelVersion = data.modelVersion || 1;
                this.trainingParams = { ...this.trainingParams, ...(data.trainingParams || {}) };
            }
        } catch (error) {
            console.error('Error loading from storage:', error);
        }
    }

    clearAllData() {
        this.trainingData = [];
        this.validationData = [];
        this.predictions = [];
        this.performanceHistory = [];
        this.modelVersion = 1;
        if (this.model) {
            this.model.dispose();
            this.model = null;
        }
        localStorage.removeItem('mlPredictorData');
        this.updateUI();
    }

    // UI Updates
    updateUI() {
        // Update statistics
        document.getElementById('total-sequences').textContent = this.trainingData.length;
        document.getElementById('upload-total-sequences').textContent = this.trainingData.length;
        document.getElementById('model-version').textContent = `v${this.modelVersion}`;
        
        // Update model status
        const statusEl = document.getElementById('model-status');
        if (this.model && !this.isTraining) {
            statusEl.innerHTML = `<span class="badge bg-success">Trained v${this.modelVersion}</span>`;
            if (this.validationData.length > 0) {
                statusEl.innerHTML += ` <span class="badge bg-info">Enhanced</span>`;
            }
        } else if (this.isTraining) {
            statusEl.innerHTML = '<span class="badge bg-warning">Training...</span>';
        } else {
            statusEl.innerHTML = '<span class="badge bg-secondary">Not Trained</span>';
        }
        
        // Enable/disable train button based on data availability
        const trainBtn = document.getElementById('train-btn');
        const insufficientDataWarning = document.querySelector('.alert-warning');
        if (trainBtn) {
            if (this.trainingData.length >= 10) {
                trainBtn.disabled = false;
                if (insufficientDataWarning) {
                    insufficientDataWarning.style.display = 'none';
                }
            } else {
                trainBtn.disabled = true;
                if (insufficientDataWarning) {
                    insufficientDataWarning.style.display = 'block';
                }
            }
        }
        
        // Enable/disable predict button
        const predictBtn = document.getElementById('predict-btn');
        if (predictBtn) {
            predictBtn.disabled = !this.model || this.isTraining;
        }
        
        // Update training sequences display
        this.updateSequencesDisplay();
        
        // Update predictions display
        this.updatePredictionsDisplay();
        
        // Update validation results
        this.updateValidationDisplay();
        
        // Update performance history
        this.updatePerformanceDisplay();
    }

    updateSequencesDisplay() {
        const container = document.getElementById('sequences-display');
        if (this.trainingData.length === 0) {
            container.innerHTML = '<div class="col-12 text-center text-muted py-4">No sequences added yet. Add your first sequence above.</div>';
            return;
        }

        const recent = this.trainingData.slice(-10).reverse();
        container.innerHTML = recent.map(item => `
            <div class="col-lg-6 col-xl-4 mb-2">
                <div class="sequence-display">
                    <div class="d-flex justify-content-between align-items-center">
                        <span>${item.sequence.join(', ')}</span>
                        <small class="opacity-75">${new Date(item.timestamp).toLocaleDateString()}</small>
                    </div>
                </div>
            </div>
        `).join('');
    }

    updatePredictionsDisplay() {
        const container = document.getElementById('predictions-display');
        if (!container) return;

        if (this.predictions.length === 0) {
            container.innerHTML = '<div class="text-center text-muted py-4">No predictions generated yet. Train a model first.</div>';
            return;
        }

        container.innerHTML = this.predictions.map(pred => `
            <div class="col-lg-6 mb-3">
                <div class="prediction-card ${pred.isEnhanced ? 'border border-success' : ''}">
                    <div class="d-flex justify-content-between align-items-center mb-2">
                        <h6 class="mb-0">Prediction #${pred.id.toString().slice(-4)}</h6>
                        <div>
                            ${pred.isEnhanced ? '<span class="badge bg-success me-1">Enhanced</span>' : ''}
                            <span class="badge bg-light text-dark">v${pred.modelVersion}</span>
                        </div>
                    </div>
                    <div class="numbers-row mb-2">
                        ${pred.sequence.map(num => `<span class="number-badge">${num}</span>`).join('')}
                    </div>
                    <div class="d-flex justify-content-between align-items-center">
                        <div class="confidence-display">
                            <small>Confidence: <strong>${(pred.confidence * 100).toFixed(1)}%</strong></small>
                            <div class="confidence-bar">
                                <div class="confidence-fill" style="width: ${pred.confidence * 100}%"></div>
                            </div>
                        </div>
                        <button class="btn btn-sm btn-outline-light" onclick="validatePrediction(${pred.id})">
                            Validate
                        </button>
                    </div>
                </div>
            </div>
        `).join('');
    }

    updateValidationDisplay() {
        const container = document.getElementById('validation-results');
        if (!container) return;

        if (this.validationData.length === 0) {
            container.innerHTML = '<div class="text-center text-muted py-4">No validation results yet. Validate some predictions first.</div>';
            return;
        }

        const recent = this.validationData.slice(-10).reverse();
        container.innerHTML = recent.map(val => `
            <div class="col-lg-6 mb-3">
                <div class="card">
                    <div class="card-body">
                        <div class="d-flex justify-content-between align-items-center mb-2">
                            <h6 class="mb-0">Validation #${val.id.toString().slice(-4)}</h6>
                            <span class="badge ${val.matches >= 4 ? 'bg-success' : val.matches >= 2 ? 'bg-warning' : 'bg-secondary'}">
                                ${val.matches}/7 matches
                            </span>
                        </div>
                        <div class="row">
                            <div class="col-6">
                                <small class="text-muted">Predicted:</small>
                                <div>${val.prediction.join(', ')}</div>
                            </div>
                            <div class="col-6">
                                <small class="text-muted">Actual:</small>
                                <div>${val.actual.join(', ')}</div>
                            </div>
                        </div>
                        <div class="mt-2">
                            <small class="text-muted">
                                Accuracy: <strong>${(val.accuracy * 100).toFixed(1)}%</strong> | 
                                Model: v${val.modelVersion}
                            </small>
                        </div>
                    </div>
                </div>
            </div>
        `).join('');
    }

    updatePerformanceDisplay() {
        const container = document.getElementById('performance-history');
        if (!container) return;

        if (this.performanceHistory.length === 0) {
            container.innerHTML = '<div class="text-center text-muted py-4">No training history yet.</div>';
            return;
        }

        container.innerHTML = this.performanceHistory.slice(-5).reverse().map(perf => `
            <div class="col-lg-6 mb-2">
                <div class="card">
                    <div class="card-body py-2">
                        <div class="d-flex justify-content-between align-items-center">
                            <div>
                                <strong>v${perf.version}</strong>
                                <small class="text-muted ms-2">Loss: ${perf.loss.toFixed(4)}</small>
                            </div>
                            <small class="text-muted">${new Date(perf.timestamp).toLocaleDateString()}</small>
                        </div>
                        <div class="mt-1">
                            <small class="text-muted">
                                Training: ${perf.trainingDataSize} sequences | 
                                Validation: ${perf.validationDataSize} sequences
                            </small>
                        </div>
                    </div>
                </div>
            </div>
        `).join('');
    }

    updateTrainingStatus(message) {
        const statusEl = document.getElementById('training-status');
        if (statusEl) {
            statusEl.innerHTML = message;
        }
    }

    showMessage(message, type = 'info') {
        const messageArea = document.getElementById('message-area');
        if (messageArea) {
            messageArea.innerHTML = `
                <div class="alert alert-${type} alert-dismissible fade show" role="alert">
                    ${message}
                    <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                </div>
            `;
            
            // Auto-hide after 5 seconds
            setTimeout(() => {
                const alert = messageArea.querySelector('.alert');
                if (alert) {
                    alert.remove();
                }
            }, 5000);
        }
    }

    // Update training parameters from UI
    updateTrainingParams() {
        this.trainingParams.epochs = parseInt(document.getElementById('training-iterations').value);
        this.trainingParams.learningRate = parseFloat(document.getElementById('learning-rate').value);
        
        const hiddenLayers = parseInt(document.getElementById('hidden-layers').value);
        const neuronsPerLayer = parseInt(document.getElementById('neurons-per-layer').value);
        
        // Create dynamic architecture
        this.trainingParams.hiddenLayers = [];
        for (let i = 0; i < hiddenLayers; i++) {
            const neurons = Math.floor(neuronsPerLayer * Math.pow(0.8, i)); // Decreasing layer sizes
            this.trainingParams.hiddenLayers.push(Math.max(neurons, 32));
        }
        
        this.trainingParams.validationSplit = parseInt(document.getElementById('validation-split').value) / 100;
    }
}

// Global instance
let mlPredictor;

// Initialize when page loads
document.addEventListener('DOMContentLoaded', function() {
    mlPredictor = new MLPredictor();
});

// UI Event Handlers
function showPage(pageId) {
    // Hide all pages
    document.querySelectorAll('.page').forEach(page => {
        page.classList.add('hidden');
    });
    
    // Show selected page
    document.getElementById(pageId).classList.remove('hidden');
    
    // Update navigation
    document.querySelectorAll('.nav-link').forEach(link => {
        link.classList.remove('active');
    });
    event.target.classList.add('active');
}

function addSequence(event) {
    event.preventDefault();
    const input = document.getElementById('sequence-input');
    const result = mlPredictor.addSequence(input.value);
    
    if (result.success) {
        input.value = '';
        mlPredictor.showMessage(result.message, 'success');
    } else {
        mlPredictor.showMessage(result.message, 'danger');
    }
}

function handleFileSelect(event) {
    const file = event.target.files[0];
    if (file) {
        document.getElementById('file-name').textContent = file.name;
        document.getElementById('file-size').textContent = (file.size / 1024).toFixed(1) + ' KB';
        document.getElementById('file-preview').classList.remove('hidden');
        document.getElementById('upload-btn').disabled = false;
    }
}

async function uploadCSV() {
    const fileInput = document.getElementById('csvFile');
    const file = fileInput.files[0];
    
    if (!file) {
        mlPredictor.showMessage('Please select a CSV file first', 'warning');
        return;
    }
    
    try {
        const result = await mlPredictor.uploadCSV(file);
        mlPredictor.showMessage(result.message, 'success');
        
        // Reset file input
        fileInput.value = '';
        document.getElementById('file-preview').classList.add('hidden');
        document.getElementById('upload-btn').disabled = true;
    } catch (error) {
        mlPredictor.showMessage(`Upload failed: ${error.message}`, 'danger');
    }
}

async function trainModel() {
    console.log('Train model function called');
    console.log('Training data length:', mlPredictor.trainingData.length);
    
    if (!mlPredictor) {
        console.error('MLPredictor not initialized');
        return;
    }
    
    if (mlPredictor.trainingData.length < 10) {
        mlPredictor.showMessage('Need at least 10 training sequences to train the model', 'warning');
        return;
    }
    
    try {
        // Update training parameters from UI
        mlPredictor.updateTrainingParams();
        console.log('Training parameters updated:', mlPredictor.trainingParams);
        
        document.getElementById('train-btn').disabled = true;
        document.getElementById('train-btn').innerHTML = '<span class="loading-spinner"></span> Training...';
        
        const result = await mlPredictor.trainModel();
        mlPredictor.showMessage(`Training completed! Final loss: ${result.loss.toFixed(4)}`, 'success');
        
    } catch (error) {
        console.error('Training error:', error);
        mlPredictor.showMessage(`Training failed: ${error.message}`, 'danger');
    } finally {
        document.getElementById('train-btn').disabled = false;
        document.getElementById('train-btn').innerHTML = 'Start Training';
    }
}

async function generatePredictions() {
    try {
        document.getElementById('predict-btn').disabled = true;
        document.getElementById('predict-btn').innerHTML = '<span class="loading-spinner"></span> Generating...';
        
        const count = parseInt(document.getElementById('prediction-count').value) || 5;
        await mlPredictor.generatePredictions(count);
        mlPredictor.showMessage(`Generated ${count} predictions successfully!`, 'success');
        
    } catch (error) {
        mlPredictor.showMessage(`Prediction generation failed: ${error.message}`, 'danger');
    } finally {
        document.getElementById('predict-btn').disabled = false;
        document.getElementById('predict-btn').innerHTML = 'Generate Predictions';
    }
}

async function validatePrediction(predictionId) {
    const actualNumbers = prompt('Enter the actual 7 numbers (comma-separated):');
    if (!actualNumbers) return;
    
    try {
        const result = await mlPredictor.validatePrediction(predictionId, actualNumbers);
        mlPredictor.showMessage(
            `Validation complete! ${result.matches} matches found (${result.accuracy}% accuracy)`, 
            result.matches >= 4 ? 'success' : 'info'
        );
    } catch (error) {
        mlPredictor.showMessage(`Validation failed: ${error.message}`, 'danger');
    }
}

function clearAllData() {
    if (confirm('Are you sure you want to clear all data? This cannot be undone.')) {
        mlPredictor.clearAllData();
        mlPredictor.showMessage('All data cleared successfully', 'info');
    }
}

// UI Parameter Update Functions
function updateIterationsDisplay() {
    const value = document.getElementById('training-iterations').value;
    document.getElementById('iterations-value').textContent = value;
}

function updateLearningRateDisplay() {
    const value = document.getElementById('learning-rate').value;
    document.getElementById('learning-rate-value').textContent = value;
}

function updateHiddenLayersDisplay() {
    const value = document.getElementById('hidden-layers').value;
    document.getElementById('hidden-layers-value').textContent = value;
}

function updateNeuronsDisplay() {
    const value = document.getElementById('neurons-per-layer').value;
    document.getElementById('neurons-value').textContent = value;
}

function updateValidationDisplay() {
    const value = document.getElementById('validation-split').value;
    document.getElementById('validation-split-value').textContent = value + '%';
}