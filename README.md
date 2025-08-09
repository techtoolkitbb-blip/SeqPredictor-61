# 7-Number Sequence ML Predictor

A sophisticated web application for machine learning-based prediction of 7-number sequences. Available in two deployment versions:

1. **Full-Stack Version**: React frontend + Node.js backend with persistent data storage
2. **Static Version**: Pure HTML/CSS/JavaScript for GitHub Pages deployment

Successfully converted from Streamlit to modern web technologies for permanent hosting.

## Features

- **Data Entry**: Manual input of 7-number sequences
- **CSV Upload**: Bulk data import from CSV files
- **Model Training**: Statistical pattern analysis for sequence prediction
- **Predictions**: Generate multiple sequence predictions with confidence scores
- **Data Visualization**: Comprehensive analysis and statistics of your data

## Deployment Options

### 1. Vercel (Recommended for Full-Stack App)

[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https://github.com/yourusername/ml-sequence-predictor)

1. Fork this repository to your GitHub account
2. Sign up for [Vercel](https://vercel.com/)
3. Connect your GitHub account
4. Import your forked repository
5. Deploy with default settings

### 2. Heroku

1. Fork this repository
2. Create a new Heroku app
3. Connect to your GitHub repository
4. Enable automatic deploys
5. Deploy the main branch

### 3. Railway

1. Fork this repository
2. Sign up for [Railway](https://railway.app/)
3. Create new project from GitHub repo
4. Deploy automatically

### 4. Netlify

1. Fork this repository
2. Sign up for [Netlify](https://netlify.com/)
3. Connect your GitHub repository
4. Set build command: `npm run build`
5. Set publish directory: `client/build`

### 5. GitHub Pages (Static Version Only)

For a client-only static version:

**Option A: Automatic Deployment**
1. Fork this repository
2. Go to repository Settings > Pages
3. Set source to "GitHub Actions"
4. Push to main branch to trigger deployment

**Option B: Manual Static File Deployment**
1. Use the `static/index.html` file provided
2. Upload directly to GitHub Pages or any static hosting
3. Fully functional with local storage (data persists in browser)

**Features Available in Static Version:**
- Full ML functionality with client-side processing
- Local data persistence using browser storage
- All visualization and analysis features
- No server required - works entirely in the browser

## Local Development

### Prerequisites

- Node.js 18+ 
- npm or yarn

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/ml-sequence-predictor.git
cd ml-sequence-predictor
```

2. Install dependencies:
```bash
npm install
cd client && npm install && cd ..
```

3. Start development server:
```bash
npm run dev
```

This will start:
- Backend server on http://localhost:5000
- Frontend development server on http://localhost:3000

### Production Build

1. Build the client:
```bash
cd client && npm run build
```

2. Start production server:
```bash
npm start
```

## API Endpoints

- `GET /api/training-data` - Get all training data
- `POST /api/training-data` - Add new sequence
- `POST /api/upload-csv` - Upload CSV file
- `POST /api/train-model` - Train the ML model
- `POST /api/predictions` - Generate predictions
- `GET /api/predictions` - Get all predictions
- `GET /api/model-status` - Get model training status
- `DELETE /api/clear-data` - Clear all data

## Data Format

### Manual Entry
Enter 7 numbers separated by commas, spaces, or semicolons:
```
5, 12, 23, 35, 42, 8, 19
```

### CSV Upload
Supported formats:
- 7 columns (one number per column)
- 1 column (all numbers separated by commas/spaces)

Example CSV:
```csv
5,12,23,35,42,8,19
1,15,27,33,45,11,22
7,14,28,31,44,9,25
```

## Technology Stack

- **Frontend**: React 18, Bootstrap 5, Chart.js
- **Backend**: Node.js, Express
- **ML**: Statistical analysis and pattern recognition
- **Deployment**: Vercel, Heroku, Railway, GitHub Pages

## Environment Variables

For production deployment, you may need to set:

- `NODE_ENV=production`
- `PORT=5000` (or your preferred port)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

MIT License - see LICENSE file for details

## Support

For issues and questions:
1. Check the GitHub Issues page
2. Create a new issue with detailed description
3. Include steps to reproduce any bugs

## Version History

### v2.0 - Web Application Conversion ✅
- **Successfully converted from Streamlit to modern web stack**
- React frontend with Bootstrap UI components
- Node.js/Express backend with RESTful API
- Static HTML version for GitHub Pages deployment
- Improved performance and deployment flexibility

### v1.0 - Original Streamlit Application
- Python-based Streamlit interface
- Machine learning model training and prediction
- CSV upload and data visualization

## Roadmap

- [ ] Enhanced ML algorithms (Neural Networks, Random Forest)
- [ ] Real-time collaboration features
- [ ] Advanced data visualization with Chart.js
- [ ] Export functionality for predictions
- [ ] User authentication and data persistence
- [ ] Mobile-optimized responsive design
- [ ] Docker containerization for easy deployment