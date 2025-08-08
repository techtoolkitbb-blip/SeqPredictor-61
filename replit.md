# DOCUMENTATION MAINTENANCE INSTRUCTIONS

**⚠️ CRITICAL: This file MUST be updated whenever changes are made to the project.**

## For AI Agents and Developers:
1. **ALWAYS** update this documentation when making ANY changes to the codebase
2. **IMMEDIATELY** add entries to the Changelog section with accurate timestamps
3. **VERIFY** that all sections reflect the current project state before completing any task
4. **UPDATE** architecture descriptions when adding/removing features or dependencies
5. **DOCUMENT** user preferences and decisions for future reference

## Auto-Update Protocol:
- When reading this file, check if updates are needed
- Before ending any session, ensure documentation is current
- Include specific timestamps in YYYY-MM-DD HH:MM format
- Reference specific files and changes made

---

# Changelog

## 2025-08-08 Latest Updates
- **Web Scraper Integration**: Added automatic lottery data scraping from South Africa Lotto website
- **Customizable Date Range**: Users can specify from/to dates for historical data collection  
- **Intelligent Data Parsing**: Extracts 6 main numbers + 1 bonus number from HTML table structure
- **Targeted Table Parsing**: Correctly identifies and parses the lottery results table (3rd table)
- **HTML Structure Handling**: Properly extracts numbers from <b> tags and bonus from button elements
- **Auto-Training Integration**: Scraped data automatically added to ML training dataset
- **Mobile Download Fix**: Implemented comprehensive mobile-friendly download system for all data exports
- **Enhanced User Experience**: Added multiple download options: mobile-optimized links, desktop downloads, and copy-to-clipboard functionality
- **Cross-Platform Compatibility**: All tables and data exports now work seamlessly on mobile devices through Replit app
- **Download Instructions**: Added detailed mobile download instructions and troubleshooting guides

## 2025-08-07 Recent Updates
- **Documentation Structure**: Added mandatory documentation maintenance instructions and changelog section
- **Workflow Status**: Streamlit ML App workflow is running successfully on port 5000
- **Server Configuration**: Application properly configured to bind to 0.0.0.0:5000 for deployment
- **Project State**: All core ML prediction functionality is operational with multi-page Streamlit interface

---

# Overview

This is a Streamlit web application that implements a machine learning system for predicting and analyzing 7-number sequences. The application allows users to input training data manually or via CSV upload, train various ML models on this data, generate predictions with probability estimates, and visualize the results. The system is designed for pattern recognition in numeric sequences, with predictions constrained to integers between 1 and 52, making it suitable for lottery number analysis, time series prediction, or other sequential data patterns within this range.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Framework**: Streamlit for web interface
- **Navigation**: Multi-page application with sidebar navigation
- **State Management**: Session state for persistent data across page interactions
- **Pages**: Data Entry, Data Upload, Model Training, Predictions, Results Checker, Data Visualization

## Backend Architecture
- **Modular Design**: Three core modules handling different responsibilities
  - `app.py`: Main application controller and UI logic
  - `data_handler.py`: Data processing and validation
  - `ml_model.py`: Machine learning model management
- **Data Flow**: Input → Processing → Training → Prediction → Visualization

## Data Processing Layer
- **Input Validation**: Ensures exactly 7 numbers per sequence
- **Format Flexibility**: Accepts comma-separated, space-separated, or mixed delimiter formats
- **Error Handling**: Comprehensive validation for NaN, infinity, and invalid number detection
- **CSV Processing**: Handles bulk data import from CSV files

## Machine Learning Architecture
- **Model Types**: Multiple algorithm support (Neural Networks, Random Forest, SVM)
- **Multi-Output Regression**: Handles prediction of complete 7-number sequences
- **Data Preparation**: Sliding window approach for sequence pattern learning
- **Feature Engineering**: Statistical variations and synthetic target generation
- **Scaling**: StandardScaler for input normalization
- **Prediction Constraints**: All predictions are integers constrained to range 1-52
- **Probability Estimation**: Monte Carlo sampling (100 iterations) to calculate confidence for each predicted number
- **Minimum Confidence**: Each position requires minimum 25% probability confidence
- **7-to-6 Selection**: Model generates 7 numbers then selects the 6 highest probability ones
- **Duplicate Prevention**: Smart algorithm ensures no duplicate numbers within each sequence, replacing lower probability duplicates with optimal alternatives
- **Summary Analytics**: Analysis of most occurring numbers and highest probability numbers across all predictions
- **Results Analysis**: Comprehensive comparison system between actual results and predictions with match highlighting and performance statistics

## Data Storage Pattern
- **Session-Based**: In-memory storage using Streamlit session state
- **No Persistence**: Data exists only during user session
- **Components Stored**: Training data, trained models, predictions, configuration state

# External Dependencies

## Python Libraries
- **streamlit**: Web application framework
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing and array operations
- **plotly**: Interactive data visualization (graph_objects and express)
- **scikit-learn**: Machine learning algorithms and utilities
  - MLPRegressor (Neural Networks)
  - RandomForestRegressor
  - SVR (Support Vector Regression)
  - MultiOutputRegressor
  - StandardScaler
  - Model evaluation metrics

## Data Format Support
- **CSV Files**: For bulk data import
- **Manual Input**: Text-based sequence entry with flexible parsing
- **Multiple Delimiters**: Comma, semicolon, and whitespace separation support