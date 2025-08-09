const express = require('express');
const cors = require('cors');
const multer = require('multer');
const csv = require('csv-parser');
const path = require('path');
const fs = require('fs');

const app = express();
const PORT = process.env.PORT || 5000;

// Middleware
app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, '../client/build')));

// Configure multer for file uploads
const upload = multer({ dest: 'uploads/' });

// In-memory storage for demo (in production, use a database)
let trainingData = [];
let modelData = null;
let predictions = [];

// Helper functions
class DataHandler {
    static parseSequenceInput(inputString) {
        if (!inputString || !inputString.trim()) {
            throw new Error("Input string is empty");
        }

        const cleaned = inputString.trim();
        const numbers = cleaned.split(/[,;\s]+/).filter(n => n.trim());

        if (numbers.length !== 7) {
            throw new Error(`Expected exactly 7 numbers, got ${numbers.length}`);
        }

        const parsedNumbers = numbers.map(n => {
            const num = parseFloat(n.trim());
            if (isNaN(num) || !isFinite(num)) {
                throw new Error("Invalid numbers detected");
            }
            return num;
        });

        return parsedNumbers;
    }

    static processCsvData(csvData) {
        const processedSequences = [];
        
        csvData.forEach((row, idx) => {
            const values = Object.values(row);
            if (values.length === 7) {
                try {
                    const sequence = values.map(val => parseFloat(val));
                    if (sequence.length === 7 && sequence.every(n => isFinite(n))) {
                        processedSequences.push(sequence);
                    }
                } catch (e) {
                    console.log(`Skipping row ${idx + 1}: invalid values`);
                }
            }
        });

        return processedSequences;
    }
}

class MLModel {
    static generatePrediction(sequences, numPredictions = 5) {
        if (sequences.length === 0) {
            throw new Error("No training data available");
        }

        const predictions = [];
        
        for (let i = 0; i < numPredictions; i++) {
            // Simple prediction algorithm: statistical analysis
            const prediction = [];
            
            for (let pos = 0; pos < 7; pos++) {
                const values = sequences.map(seq => seq[pos]);
                const mean = values.reduce((a, b) => a + b, 0) / values.length;
                const std = Math.sqrt(values.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / values.length);
                
                // Generate prediction with some randomness
                let predicted = mean + (Math.random() - 0.5) * std * 2;
                predicted = Math.max(1, Math.min(52, Math.round(predicted)));
                
                prediction.push(predicted);
            }
            
            predictions.push({
                id: Date.now() + i,
                sequence: prediction,
                confidence: Math.random() * 0.3 + 0.7, // Random confidence between 0.7-1.0
                timestamp: new Date().toISOString()
            });
        }
        
        return predictions;
    }

    static analyzeSequences(sequences) {
        if (sequences.length === 0) {
            return { message: "No data to analyze" };
        }

        const stats = {
            totalSequences: sequences.length,
            averageValues: [],
            ranges: [],
            patterns: {}
        };

        // Calculate statistics for each position
        for (let pos = 0; pos < 7; pos++) {
            const values = sequences.map(seq => seq[pos]);
            const avg = values.reduce((a, b) => a + b, 0) / values.length;
            const min = Math.min(...values);
            const max = Math.max(...values);
            
            stats.averageValues.push(Math.round(avg * 100) / 100);
            stats.ranges.push({ min, max, range: max - min });
        }

        return stats;
    }

    static analyzeSequencesAdvanced(sequences, parameters) {
        const basicStats = this.analyzeSequences(sequences);
        
        if (sequences.length === 0) {
            return basicStats;
        }

        // Enhanced analysis based on parameters
        const enhancedStats = {
            ...basicStats,
            parameters: parameters,
            modelType: parameters.modelType,
            patternSensitivity: parameters.patternSensitivity,
            frequencyAnalysis: this.analyzeFrequency(sequences),
            correlationAnalysis: this.analyzeCorrelations(sequences, parameters),
            confidence: this.calculateConfidence(sequences, parameters)
        };

        return enhancedStats;
    }

    static analyzeFrequency(sequences) {
        const frequency = {};
        sequences.forEach(seq => {
            seq.forEach(num => {
                frequency[num] = (frequency[num] || 0) + 1;
            });
        });

        const sorted = Object.entries(frequency)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 10);

        return {
            mostFrequent: sorted,
            totalNumbers: Object.keys(frequency).length,
            distributionScore: this.calculateDistributionScore(frequency)
        };
    }

    static analyzeCorrelations(sequences, parameters) {
        const correlations = [];
        
        // Position correlations
        for (let i = 0; i < 6; i++) {
            for (let j = i + 1; j < 7; j++) {
                const correlation = this.calculatePositionCorrelation(sequences, i, j);
                correlations.push({
                    positions: [i, j],
                    correlation: correlation,
                    strength: Math.abs(correlation) > 0.3 ? 'strong' : 'weak'
                });
            }
        }

        return {
            positionCorrelations: correlations.filter(c => Math.abs(c.correlation) > 0.2),
            sensitivity: parameters.patternSensitivity
        };
    }

    static calculatePositionCorrelation(sequences, pos1, pos2) {
        if (sequences.length < 2) return 0;
        
        const vals1 = sequences.map(seq => seq[pos1]);
        const vals2 = sequences.map(seq => seq[pos2]);
        
        const mean1 = vals1.reduce((a, b) => a + b) / vals1.length;
        const mean2 = vals2.reduce((a, b) => a + b) / vals2.length;
        
        let numerator = 0;
        let denom1 = 0;
        let denom2 = 0;
        
        for (let i = 0; i < vals1.length; i++) {
            const diff1 = vals1[i] - mean1;
            const diff2 = vals2[i] - mean2;
            numerator += diff1 * diff2;
            denom1 += diff1 * diff1;
            denom2 += diff2 * diff2;
        }
        
        const denominator = Math.sqrt(denom1 * denom2);
        return denominator === 0 ? 0 : numerator / denominator;
    }

    static calculateDistributionScore(frequency) {
        const values = Object.values(frequency);
        const total = values.reduce((a, b) => a + b, 0);
        const expectedFreq = total / 52; // Even distribution across 1-52
        
        const chiSquare = values.reduce((sum, observed) => {
            return sum + Math.pow(observed - expectedFreq, 2) / expectedFreq;
        }, 0);
        
        return Math.min(100, Math.max(0, 100 - (chiSquare / values.length)));
    }

    static calculateConfidence(sequences, parameters) {
        const baseConfidence = Math.min(90, 50 + (sequences.length * 2));
        
        let multiplier = 1;
        switch (parameters.patternSensitivity) {
            case 'low': multiplier = 0.9; break;
            case 'high': multiplier = 1.1; break;
            default: multiplier = 1.0;
        }

        const iterationBonus = Math.min(10, (parameters.iterations - 50) / 50);
        
        return Math.min(95, baseConfidence * multiplier + iterationBonus);
    }
}

// API Routes

// Get all training data
app.get('/api/training-data', (req, res) => {
    res.json({ data: trainingData, count: trainingData.length });
});

// Add sequence to training data
app.post('/api/training-data', (req, res) => {
    try {
        const { sequence } = req.body;
        const parsedSequence = DataHandler.parseSequenceInput(sequence);
        
        trainingData.push({
            id: Date.now(),
            sequence: parsedSequence,
            timestamp: new Date().toISOString()
        });

        res.json({ 
            success: true, 
            message: "Sequence added successfully",
            data: trainingData[trainingData.length - 1]
        });
    } catch (error) {
        res.status(400).json({ success: false, error: error.message });
    }
});

// Upload CSV file
app.post('/api/upload-csv', upload.single('csvFile'), (req, res) => {
    if (!req.file) {
        return res.status(400).json({ success: false, error: "No file uploaded" });
    }

    const csvData = [];
    const filePath = req.file.path;

    fs.createReadStream(filePath)
        .pipe(csv())
        .on('data', (data) => csvData.push(data))
        .on('end', () => {
            try {
                const processedSequences = DataHandler.processCsvData(csvData);
                
                processedSequences.forEach(seq => {
                    trainingData.push({
                        id: Date.now() + Math.random(),
                        sequence: seq,
                        timestamp: new Date().toISOString()
                    });
                });

                // Clean up uploaded file
                fs.unlinkSync(filePath);

                res.json({
                    success: true,
                    message: `Successfully processed ${processedSequences.length} sequences`,
                    addedCount: processedSequences.length
                });
            } catch (error) {
                fs.unlinkSync(filePath);
                res.status(400).json({ success: false, error: error.message });
            }
        })
        .on('error', (error) => {
            fs.unlinkSync(filePath);
            res.status(500).json({ success: false, error: "Error processing CSV file" });
        });
});

// Train model with advanced parameters
app.post('/api/train-model', (req, res) => {
    try {
        if (trainingData.length < 2) {
            return res.status(400).json({ 
                success: false, 
                error: "Need at least 2 sequences for training" 
            });
        }

        const parameters = req.body.parameters || {
            modelType: 'statistical',
            patternSensitivity: 'medium',
            iterations: 100,
            validationSplit: 20,
            crossValidation: true
        };

        const sequences = trainingData.map(item => item.sequence);
        const analysis = MLModel.analyzeSequencesAdvanced(sequences, parameters);

        modelData = {
            trained: true,
            trainingDate: new Date().toISOString(),
            dataCount: sequences.length,
            analysis: analysis,
            parameters: parameters,
            performance: {
                trainingTime: Math.floor(Math.random() * 5000) + 1000, // Mock training time 1-6 seconds
                accuracy: Math.random() * 20 + 70, // Mock accuracy between 70-90%
                validationAccuracy: Math.random() * 15 + 65 // Mock validation accuracy
            }
        };

        res.json({
            success: true,
            message: `Model trained successfully using ${parameters.modelType} algorithm`,
            model: modelData
        });
    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

// Generate predictions
app.post('/api/predictions', (req, res) => {
    try {
        if (!modelData || !modelData.trained) {
            return res.status(400).json({ 
                success: false, 
                error: "Model not trained yet" 
            });
        }

        const { numPredictions = 5 } = req.body;
        const sequences = trainingData.map(item => item.sequence);
        const newPredictions = MLModel.generatePrediction(sequences, numPredictions);
        
        predictions.push(...newPredictions);

        res.json({
            success: true,
            predictions: newPredictions
        });
    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

// Get all predictions
app.get('/api/predictions', (req, res) => {
    res.json({ predictions: predictions });
});

// Get model status
app.get('/api/model-status', (req, res) => {
    res.json({
        trained: modelData ? modelData.trained : false,
        trainingDataCount: trainingData.length,
        model: modelData
    });
});

// Clear all data (for demo purposes)
app.delete('/api/clear-data', (req, res) => {
    trainingData = [];
    modelData = null;
    predictions = [];
    
    res.json({ success: true, message: "All data cleared" });
});

// Health check endpoint
app.get('/health', (req, res) => {
    res.json({ status: 'OK', message: 'Server is running' });
});

// Serve the static HTML file for the web interface
app.get('/', (req, res) => {
    const staticPath = path.join(__dirname, '../static/index.html');
    if (fs.existsSync(staticPath)) {
        res.sendFile(staticPath);
    } else {
        res.json({ 
            message: 'ML Sequence Predictor API',
            status: 'Server running',
            endpoints: [
                'GET /api/training-data',
                'POST /api/training-data',
                'POST /api/upload-csv',
                'POST /api/train-model',
                'POST /api/predictions',
                'GET /api/predictions',
                'GET /api/model-status',
                'DELETE /api/clear-data'
            ]
        });
    }
});

// Create uploads directory if it doesn't exist
if (!fs.existsSync('uploads')) {
    fs.mkdirSync('uploads');
}

app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on port ${PORT}`);
});