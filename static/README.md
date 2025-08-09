# 7-Number Sequence ML Predictor

A comprehensive machine learning web application for predicting and analyzing 7-number sequences using advanced neural networks with supervised reinforcement learning capabilities.

## 🚀 Features

### Enhanced Neural Network Training
- **Real Functional Training**: Fully operational neural network using TensorFlow.js (no longer a static demo)
- **Massive Parameter Limits**: Support for up to 10,000 epochs and 2,000 neurons per layer
- **Advanced Architectures**: Multiple layer configurations including Ultra (1200-800-400) setup
- **GPU Acceleration**: Automatic GPU acceleration when available in browser

### Supervised Reinforcement Learning
- **Model Learning**: Neural network learns from validated prediction results
- **Automatic Retraining**: Model automatically retrains using old + new validated data
- **Performance Tracking**: Comprehensive model versioning and accuracy improvement tracking
- **Adaptive Learning**: Automatically adjusts learning rates during retraining cycles

### Data Management
- **CSV Upload**: Bulk import of training sequences from CSV files
- **Manual Entry**: Individual sequence entry with flexible parsing
- **Data Validation**: Comprehensive validation ensuring 7 numbers between 1-52
- **Persistent Storage**: Browser-based storage with automatic save/load

### Advanced Prediction Engine
- **Enhanced Predictions**: Uses patterns from successful validation data
- **Confidence Scoring**: Monte Carlo sampling for confidence calculation
- **Duplicate Prevention**: Smart algorithm ensures unique numbers in predictions
- **Model Versioning**: Track prediction improvements across training cycles

### Results Validation & Learning
- **Results Checker**: Compare predictions against actual outcomes
- **Accuracy Metrics**: Detailed performance analysis and match tracking
- **Learning Integration**: Successful predictions influence future training
- **Performance History**: Complete tracking of model improvements over time

## 🛠️ Technical Specifications

### Neural Network Architecture
- **Framework**: TensorFlow.js for browser-based machine learning
- **Maximum Parameters**: 
  - Epochs: 10,000
  - Neurons per Layer: 2,000
  - Hidden Layers: 15
- **Optimization**: Adam optimizer with adaptive learning rates
- **Regularization**: L2 regularization and dropout for overfitting prevention
- **Early Stopping**: Patience-based early stopping to prevent overfitting

### Data Processing
- **Input Format**: 7 numbers between 1-52
- **Feature Engineering**: Statistical variations and position-based features
- **Validation Split**: Configurable validation percentage (10-40%)
- **Cross-Validation**: Optional cross-validation for robust performance estimation

### Storage & Persistence
- **Local Storage**: Browser-based persistence using localStorage
- **Data Format**: JSON serialization for all application data
- **Export/Import**: CSV export functionality for data portability

## 📦 Deployment Options

### GitHub Pages Deployment

1. **Fork/Upload to GitHub Repository**:
   ```bash
   # Create new repository on GitHub
   # Upload all files from the 'static' folder to repository root
   ```

2. **Enable GitHub Pages**:
   - Go to repository Settings → Pages
   - Select "Deploy from a branch"
   - Choose "main" branch and "/ (root)" folder
   - Your app will be available at: `https://yourusername.github.io/your-repo-name`

### Vercel Deployment

1. **Connect to Vercel**:
   - Visit [vercel.com](https://vercel.com)
   - Import your GitHub repository
   - No build configuration needed (static files)

2. **Automatic Deployment**:
   - Vercel will automatically deploy your application
   - Any pushes to main branch will trigger redeployment
   - Custom domain support available

### Netlify Deployment

1. **Drag & Drop Deployment**:
   - Visit [netlify.com](https://netlify.com)
   - Drag the entire 'static' folder to Netlify deploy area
   - Instant deployment with custom URL

2. **Git Integration**:
   - Connect your GitHub repository
   - Automatic deployments on git push
   - Branch previews and form handling available

### Other Hosting Platforms

The application is a static website and can be deployed on:
- **Firebase Hosting**
- **AWS S3 + CloudFront**
- **Azure Static Web Apps**
- **Surge.sh**
- **Any static hosting service**

## 🔧 Local Development

1. **Download Files**:
   ```bash
   # Download index.html and app.js to a folder
   ```

2. **Serve Locally**:
   ```bash
   # Using Python 3
   python -m http.server 8000
   
   # Using Node.js
   npx serve .
   
   # Using Live Server (VS Code extension)
   # Right-click index.html → Open with Live Server
   ```

3. **Access Application**:
   - Open browser to `http://localhost:8000`
   - All features work offline after initial load

## 📊 Usage Guide

### 1. Data Entry
- **Manual Entry**: Add individual 7-number sequences
- **CSV Upload**: Bulk import from spreadsheets
- **Format**: Numbers 1-52, comma/space/semicolon separated

### 2. Model Training
- **Configure Parameters**: Adjust epochs, neurons, layers, learning rate
- **Enable Features**: Turn on cross-validation and reinforcement learning
- **Start Training**: Monitor real-time progress and performance metrics
- **View Results**: Analyze training history and model performance

### 3. Generate Predictions
- **Set Count**: Choose number of predictions (1-10)
- **Generate**: Create predictions using trained model
- **Review Confidence**: Check confidence scores for each prediction
- **Enhanced Models**: See improved predictions from retrained models

### 4. Validate Results
- **Select Prediction**: Choose prediction to validate
- **Enter Actual**: Input actual 7-number result
- **Analyze Matches**: See detailed match analysis
- **Trigger Learning**: Automatic retraining after validation

### 5. View Analytics
- **Position Statistics**: Analyze number patterns by position
- **Frequency Analysis**: Most common numbers and combinations
- **Performance Trends**: Model improvement over time
- **Data Visualization**: Charts and graphs of training data

## 🧠 Machine Learning Details

### Training Process
1. **Data Preparation**: Sliding window approach for sequence learning
2. **Feature Extraction**: Position-based features with statistical variations
3. **Model Architecture**: Dense layers with ReLU activation and dropout
4. **Training**: Adam optimization with validation split and early stopping
5. **Performance Tracking**: Loss monitoring and accuracy measurement

### Reinforcement Learning
1. **Validation Input**: User provides actual results for predictions
2. **Match Analysis**: System calculates accuracy and match patterns
3. **Data Integration**: Successful patterns added to training dataset
4. **Automatic Retraining**: Model retrains with enhanced dataset
5. **Improved Predictions**: New predictions benefit from validated patterns

### Neural Network Enhancements
- **Warm Start Training**: Incremental learning from previous model states
- **Adaptive Parameters**: Learning rate adjustment during retraining
- **Model Versioning**: Track improvements across training iterations
- **Performance Metrics**: Comprehensive accuracy and loss tracking

## 🔒 Privacy & Security

- **No Server Required**: All processing happens in your browser
- **Local Storage**: Data never leaves your device
- **No Analytics**: No tracking or data collection
- **Offline Capable**: Works without internet after initial load

## 🆘 Troubleshooting

### Common Issues
1. **Model Not Training**: Ensure at least 10 training sequences
2. **Low Accuracy**: Add more diverse training data
3. **Performance Issues**: Reduce network size or training epochs
4. **Browser Compatibility**: Use modern browsers with WebGL support

### Browser Requirements
- **Chrome/Edge**: Recommended for best performance
- **Firefox**: Supported with good performance
- **Safari**: Supported but may have reduced performance
- **WebGL**: Required for TensorFlow.js acceleration

## 📈 Performance Tips

1. **Data Quality**: More diverse training data improves accuracy
2. **Training Parameters**: Balance epochs and network size for your dataset
3. **Validation**: Regular validation improves model through reinforcement learning
4. **Browser Performance**: Use dedicated tab for intensive training

## 🤝 Contributing

This is an open-source project. Contributions welcome for:
- Additional neural network architectures
- Enhanced prediction algorithms
- UI/UX improvements
- Performance optimizations
- Mobile responsiveness

## 📄 License

MIT License - Feel free to use, modify, and distribute.

---

**Ready to deploy!** This application runs entirely in the browser with no server required. Simply upload to any static hosting service and start predicting!