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

// Train model (simplified)
app.post('/api/train-model', (req, res) => {
    try {
        if (trainingData.length < 2) {
            return res.status(400).json({ 
                success: false, 
                error: "Need at least 2 sequences for training" 
            });
        }

        const sequences = trainingData.map(item => item.sequence);
        const analysis = MLModel.analyzeSequences(sequences);

        modelData = {
            trained: true,
            trainingDate: new Date().toISOString(),
            dataCount: sequences.length,
            analysis: analysis
        };

        res.json({
            success: true,
            message: "Model trained successfully",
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