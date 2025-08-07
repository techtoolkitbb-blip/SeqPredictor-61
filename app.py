import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from ml_model import SequencePredictor
from data_handler import DataHandler
import io

def main():
    st.title("🔢 7-Number Sequence ML Predictor")
    st.write("Train machine learning models on 7-number sequences and generate predictions")
    
    # Initialize session state
    if 'data_handler' not in st.session_state:
        st.session_state.data_handler = DataHandler()
    if 'model' not in st.session_state:
        st.session_state.model = SequencePredictor()
    if 'training_data' not in st.session_state:
        st.session_state.training_data = []
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    if 'predictions' not in st.session_state:
        st.session_state.predictions = []
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["Data Entry", "Data Upload", "Model Training", "Predictions", "Results Checker", "Data Visualization"]
    )
    
    if page == "Data Entry":
        data_entry_page()
    elif page == "Data Upload":
        data_upload_page()
    elif page == "Model Training":
        model_training_page()
    elif page == "Predictions":
        predictions_page()
    elif page == "Results Checker":
        results_checker_page()
    elif page == "Data Visualization":
        visualization_page()

def data_entry_page():
    st.header("📝 Manual Data Entry")
    
    st.write("Enter 7 numbers for each sequence (separated by commas or spaces)")
    st.info("📋 Numbers should be between 1 and 51 for optimal predictions")
    
    # Manual data entry
    with st.form("data_entry_form"):
        sequence_input = st.text_input(
            "Enter 7 numbers:",
            placeholder="e.g., 7, 12, 23, 31, 42, 48, 51 or 5 15 25 35 45 50 2"
        )
        submitted = st.form_submit_button("Add Sequence")
        
        if submitted and sequence_input:
            try:
                # Parse the input
                sequence = st.session_state.data_handler.parse_sequence_input(sequence_input)
                if sequence:
                    st.session_state.training_data.append(sequence)
                    st.success(f"✅ Added sequence: {sequence}")
                    st.rerun()
            except Exception as e:
                st.error(f"❌ Error adding sequence: {str(e)}")
    
    # Bulk entry
    st.subheader("Bulk Entry")
    with st.form("bulk_entry_form"):
        bulk_input = st.text_area(
            "Enter multiple sequences (one per line):",
            placeholder="7, 12, 23, 31, 42, 48, 51\n5, 15, 25, 35, 45, 50, 2\n3, 18, 29, 33, 41, 47, 49\n...",
            height=150
        )
        bulk_submitted = st.form_submit_button("Add All Sequences")
        
        if bulk_submitted and bulk_input:
            lines = bulk_input.strip().split('\n')
            added_count = 0
            error_count = 0
            
            for line in lines:
                if line.strip():
                    try:
                        sequence = st.session_state.data_handler.parse_sequence_input(line.strip())
                        if sequence:
                            st.session_state.training_data.append(sequence)
                            added_count += 1
                    except Exception:
                        error_count += 1
            
            if added_count > 0:
                st.success(f"✅ Added {added_count} sequences")
            if error_count > 0:
                st.warning(f"⚠️ Failed to add {error_count} sequences (invalid format)")
            if added_count > 0:
                st.rerun()
    
    # Display current data
    display_current_data()

def data_upload_page():
    st.header("📁 CSV Data Upload")
    
    st.write("Upload a CSV file containing 7-number sequences. Each row should contain exactly 7 numbers.")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type="csv",
        help="CSV file should have 7 columns with numeric data, or 1 column with comma-separated values"
    )
    
    if uploaded_file is not None:
        try:
            # Read the CSV file
            df = pd.read_csv(uploaded_file)
            st.write("Preview of uploaded data:")
            st.dataframe(df.head())
            
            if st.button("Process CSV Data"):
                processed_data = st.session_state.data_handler.process_csv_data(df)
                
                if processed_data:
                    st.session_state.training_data.extend(processed_data)
                    st.success(f"✅ Successfully added {len(processed_data)} sequences from CSV")
                    st.rerun()
                else:
                    st.error("❌ No valid sequences found in the CSV file")
                    
        except Exception as e:
            st.error(f"❌ Error processing CSV file: {str(e)}")
    
    # Sample CSV download
    st.subheader("📋 Sample CSV Format")
    sample_data = pd.DataFrame({
        'col1': [7, 5, 3],
        'col2': [12, 15, 18], 
        'col3': [23, 25, 29],
        'col4': [31, 35, 33],
        'col5': [42, 45, 41],
        'col6': [48, 50, 47],
        'col7': [51, 2, 49]
    })
    
    st.dataframe(sample_data)
    
    csv_buffer = io.StringIO()
    sample_data.to_csv(csv_buffer, index=False)
    st.download_button(
        label="📥 Download Sample CSV",
        data=csv_buffer.getvalue(),
        file_name="sample_sequences.csv",
        mime="text/csv"
    )
    
    # Display current data
    display_current_data()

def model_training_page():
    st.header("🤖 Model Training")
    
    if len(st.session_state.training_data) == 0:
        st.warning("⚠️ No training data available. Please add sequences first.")
        return
    
    st.write(f"Training data: {len(st.session_state.training_data)} sequences")
    
    # Model configuration
    col1, col2 = st.columns(2)
    
    with col1:
        model_type = st.selectbox(
            "Select Model Type:",
            ["Neural Network", "Random Forest", "Support Vector Regression"]
        )
    
    with col2:
        test_size = st.slider(
            "Test Set Size (%)",
            min_value=10,
            max_value=50,
            value=20,
            help="Percentage of data to use for testing"
        )
    
    # Advanced parameters
    with st.expander("Advanced Parameters"):
        if model_type == "Neural Network":
            hidden_layers = st.slider("Hidden Layer Size", 10, 200, 100)
            max_iterations = st.slider("Max Iterations", 100, 2000, 500)
        elif model_type == "Random Forest":
            n_estimators = st.slider("Number of Trees", 10, 200, 100)
            max_depth = st.slider("Max Depth", 3, 20, 10)
        else:  # SVR
            kernel = st.selectbox("Kernel", ["rbf", "linear", "poly"])
            C = st.slider("Regularization (C)", 0.1, 10.0, 1.0)
    
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training model..."):
            try:
                # Prepare training parameters
                params = {}
                if model_type == "Neural Network":
                    params = {"hidden_layer_sizes": (hidden_layers,), "max_iter": max_iterations}
                elif model_type == "Random Forest":
                    params = {"n_estimators": n_estimators, "max_depth": max_depth}
                else:  # SVR
                    params = {"kernel": kernel, "C": C}
                
                # Train the model
                results = st.session_state.model.train(
                    st.session_state.training_data,
                    model_type=model_type,
                    test_size=test_size/100,
                    **params
                )
                
                st.session_state.model_trained = True
                
                # Display results
                st.success("✅ Model training completed!")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Training Score", f"{results['train_score']:.4f}")
                with col2:
                    st.metric("Test Score", f"{results['test_score']:.4f}")
                with col3:
                    st.metric("Mean Absolute Error", f"{results['mae']:.4f}")
                
                # Feature importance (if available)
                if 'feature_importance' in results:
                    st.subheader("📊 Feature Importance")
                    importance_df = pd.DataFrame({
                        'Position': [f'Pos {i+1}' for i in range(7)],
                        'Importance': results['feature_importance']
                    })
                    
                    fig = px.bar(
                        importance_df, 
                        x='Position', 
                        y='Importance',
                        title="Feature Importance by Position"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Error training model: {str(e)}")

def predictions_page():
    st.header("🔮 Generate Predictions")
    
    if not st.session_state.model_trained:
        st.warning("⚠️ Please train a model first before generating predictions.")
        return
    
    st.info("🎯 All predictions will be unique integers between 1 and 52 (no duplicates in each sequence). Model generates 7 numbers then selects the 6 highest probability ones. Each position has minimum 25% confidence.")
    
    with st.expander("📊 Understanding Probabilities"):
        st.write("""
        **How Probabilities Work:**
        
        - **Individual Probability**: Shows how confident the model is that each specific number will appear in that position
        - **Overall Confidence**: The average confidence across all 6 selected positions for that prediction
        - **Calculation Method**: The model generates 100 different predictions using slight variations, then calculates how often each number appears in each position
        - **Duplicate Prevention**: If the same number would appear twice, the system keeps the higher probability occurrence and replaces the lower probability one with the next best alternative
        
        **What the percentages mean:**
        - **70%+**: High confidence - the model strongly believes this number will appear
        - **50-70%**: Moderate confidence - reasonable likelihood based on patterns
        - **25-50%**: Lower confidence - meets minimum threshold but less certain
        - **Below 25%**: Numbers below this threshold are filtered out
        
        The model generates 7 numbers with minimum 25% confidence, then selects the 6 highest probability ones. All sequences guarantee 6 unique numbers.
        """)
    
    st.subheader("Single Prediction")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        num_predictions = st.slider(
            "Number of predictions to generate:",
            min_value=1,
            max_value=50,
            value=5
        )
    
    with col2:
        if st.button("🎯 Generate Predictions", type="primary"):
            with st.spinner("Generating predictions..."):
                try:
                    new_predictions = st.session_state.model.predict(num_predictions)
                    st.session_state.predictions.extend(new_predictions)
                    st.success(f"✅ Generated {len(new_predictions)} new predictions!")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error generating predictions: {str(e)}")
    
    # Display predictions
    if st.session_state.predictions:
        st.subheader("📈 Generated Predictions with Probabilities")
        
        # Create a more detailed display
        for idx, pred in enumerate(st.session_state.predictions):
            st.subheader(f"Prediction {idx + 1}")
            
            # Check if this is new format with probabilities
            if isinstance(pred, dict) and 'numbers' in pred:
                numbers = pred['numbers']
                probabilities = pred['probabilities']
                confidence = pred['overall_confidence']
                
                # Display numbers with probabilities
                col1, col2, col3 = st.columns([2, 2, 1])
                
                with col1:
                    st.write("**Numbers:**")
                    numbers_str = " - ".join([str(num) for num in numbers])
                    st.write(f"**{numbers_str}**")
                
                with col2:
                    st.write("**Individual Probabilities:**")
                    prob_str = " - ".join([f"{prob}%" for prob in probabilities])
                    st.write(prob_str)
                
                with col3:
                    st.metric("Overall Confidence", f"{confidence}%")
                    # Show unique validation
                    if pred.get('unique_numbers', True):
                        st.success("✅ All Unique")
                    else:
                        st.warning("⚠️ Check Duplicates")
                
                # Create a detailed table
                detail_df = pd.DataFrame({
                    'Position': [f'Pos {i+1}' for i in range(len(numbers))],
                    'Number': numbers,
                    'Probability': [f"{prob}%" for prob in probabilities]
                })
                st.dataframe(detail_df, use_container_width=True, hide_index=True)
                
            else:
                # Legacy format - just numbers
                if isinstance(pred, list) and len(pred) == 7:
                    numbers_str = " - ".join([str(num) for num in pred])
                    st.write(f"**Numbers:** {numbers_str}")
                    st.info("⚠️ No probability data available for this prediction")
            
            st.divider()
        
        # Prediction Summary Statistics
        st.subheader("📊 Prediction Summary Statistics")
        
        if st.session_state.model and hasattr(st.session_state.model, 'get_prediction_summary'):
            summary_stats = st.session_state.model.get_prediction_summary(st.session_state.predictions)
            
            if summary_stats:
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Predictions", summary_stats['total_predictions'])
                
                with col2:
                    st.metric("Unique Numbers Used", summary_stats['unique_numbers_used'])
                
                with col3:
                    st.metric("Number Range", "1-52")
                
                st.markdown("---")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("🔥 Most Occurring Numbers")
                    if summary_stats['most_occurring']:
                        most_occurring_df = pd.DataFrame(
                            summary_stats['most_occurring'],
                            columns=['Number', 'Occurrences']
                        )
                        most_occurring_df['Percentage'] = round(
                            (most_occurring_df['Occurrences'] / summary_stats['total_predictions']) * 100, 1
                        )
                        st.dataframe(most_occurring_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("No data available")
                
                with col2:
                    st.subheader("⭐ Highest Average Probability")
                    if summary_stats['highest_probability']:
                        highest_prob_df = pd.DataFrame(
                            summary_stats['highest_probability'],
                            columns=['Number', 'Avg Probability (%)']
                        )
                        st.dataframe(highest_prob_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("No data available")
        
        # Summary table for download
        st.subheader("📋 Summary Table")
        summary_data = []
        for idx, pred in enumerate(st.session_state.predictions):
            if isinstance(pred, dict) and 'numbers' in pred:
                row = {'Prediction': f'Prediction {idx + 1}'}
                for i, (num, prob) in enumerate(zip(pred['numbers'], pred['probabilities'])):
                    row[f'Num_{i+1}'] = num
                    row[f'Prob_{i+1}'] = f"{prob}%"
                row['Overall_Confidence'] = f"{pred['overall_confidence']}%"
                summary_data.append(row)
            else:
                # Legacy format
                if isinstance(pred, list) and len(pred) == 7:
                    row = {'Prediction': f'Prediction {idx + 1}'}
                    for i, num in enumerate(pred):
                        row[f'Num_{i+1}'] = num
                        row[f'Prob_{i+1}'] = "N/A"
                    row['Overall_Confidence'] = "N/A"
                    summary_data.append(row)
        
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True)
        
        # Download predictions - handle different export formats
        if summary_data:
            csv_buffer = io.StringIO()
            
            # Check if we have probability data to determine export format
            has_probabilities = any('probabilities' in pred for pred in st.session_state.predictions if isinstance(pred, dict))
            
            if has_probabilities:
                # Export in alternating format: PredID, Num1, Prob1, Num2, Prob2, etc.
                export_data = []
                for idx, pred in enumerate(st.session_state.predictions):
                    if isinstance(pred, dict) and 'numbers' in pred:
                        row = [f'Prediction_{idx + 1}']
                        for i, (num, prob) in enumerate(zip(pred['numbers'], pred['probabilities'])):
                            row.extend([num, f"{prob}%"])
                        export_data.append(row)
                
                headers = ['PredID']
                for i in range(1, 7):  # Changed from 8 to 7 for 6 numbers
                    headers.extend([f'Num{i}', f'Prob{i}'])
                
                export_df = pd.DataFrame(export_data, columns=headers)
                export_df.to_csv(csv_buffer, index=False)
                
                st.download_button(
                    label="📥 Download Predictions (Excel Compatible Format)",
                    data=csv_buffer.getvalue(),
                    file_name="predictions_alternating_format.csv",
                    mime="text/csv"
                )
            else:
                # Fallback to summary format
                summary_df.to_csv(csv_buffer, index=False)
                st.download_button(
                    label="📥 Download Predictions CSV",
                    data=csv_buffer.getvalue(),
                    file_name="predictions.csv",
                    mime="text/csv"
                )
        
        if st.button("🗑️ Clear Predictions"):
            st.session_state.predictions = []
            st.rerun()

def results_checker_page():
    st.header("🎯 Results Checker")
    
    st.write("Compare your actual results with predictions to see how well the model performed.")
    
    # Input for actual results
    st.subheader("📋 Enter Your Actual Results")
    with st.form("results_input_form"):
        actual_results = st.text_input(
            "Enter your 7 winning numbers:",
            placeholder="e.g., 7, 12, 23, 31, 42, 48, 51",
            help="Enter exactly 7 numbers between 1 and 51"
        )
        results_submitted = st.form_submit_button("Set Actual Results")
        
        if results_submitted and actual_results:
            try:
                # Parse the actual results
                actual_sequence = st.session_state.data_handler.parse_sequence_input(actual_results)
                if actual_sequence:
                    st.session_state.actual_results = actual_sequence
                    st.success(f"✅ Actual results set: {actual_sequence}")
                    st.rerun()
            except Exception as e:
                st.error(f"❌ Error parsing results: {str(e)}")
    
    # Display current actual results
    if hasattr(st.session_state, 'actual_results') and st.session_state.actual_results:
        st.info(f"📊 Current actual results: {' - '.join(map(str, st.session_state.actual_results))}")
    
    # Upload predictions file
    st.subheader("📁 Upload Predictions File")
    uploaded_predictions = st.file_uploader(
        "Upload your predictions file",
        type=["csv", "xlsx"],
        help="Upload the CSV or Excel file you downloaded from the Predictions page"
    )
    
    if uploaded_predictions is not None:
        try:
            # Read the predictions file (CSV or Excel)
            if uploaded_predictions.name.endswith('.xlsx'):
                predictions_df = pd.read_excel(uploaded_predictions)
            else:
                predictions_df = pd.read_csv(uploaded_predictions)
            
            st.write("Preview of uploaded predictions:")
            st.dataframe(predictions_df.head())
            
            # Check if we have actual results to compare
            if hasattr(st.session_state, 'actual_results') and st.session_state.actual_results:
                st.subheader("🔍 Results Analysis")
                
                # Analyze the predictions
                analysis_results = analyze_predictions(predictions_df, st.session_state.actual_results)
                
                # Display summary statistics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Predictions", analysis_results['total_predictions'])
                with col2:
                    st.metric("Best Match", f"{analysis_results['best_match']} numbers")
                with col3:
                    st.metric("Average Matches", f"{analysis_results['avg_matches']:.1f}")
                with col4:
                    if analysis_results['perfect_match']:
                        st.metric("Perfect Match", "YES! 🎉")
                    else:
                        st.metric("Perfect Match", "No")
                
                # Display detailed results table
                st.subheader("📋 Detailed Comparison")
                
                results_table = create_results_table(predictions_df, st.session_state.actual_results)
                
                # Style the dataframe to highlight matches
                styled_df = style_results_table(results_table)
                st.dataframe(styled_df, use_container_width=True)
                
                # Show best performing predictions
                if analysis_results['best_predictions']:
                    st.subheader("🏆 Best Performing Predictions")
                    for i, (idx, matches, sequence, confidence) in enumerate(analysis_results['best_predictions'][:5]):
                        with st.expander(f"Prediction {idx} - {matches} matches ({confidence}% confidence)"):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.write("**Predicted Numbers:**")
                                pred_str = " - ".join([str(num) for num in sequence])
                                st.write(pred_str)
                            with col2:
                                st.write("**Matches:**")
                                actual_set = set(st.session_state.actual_results)
                                matches_list = [num for num in sequence if num in actual_set]
                                if matches_list:
                                    st.write(" - ".join([str(num) for num in matches_list]))
                                else:
                                    st.write("No matches")
                
                # Download detailed results
                csv_buffer = io.StringIO()
                results_table.to_csv(csv_buffer, index=False)
                st.download_button(
                    label="📥 Download Results Analysis CSV",
                    data=csv_buffer.getvalue(),
                    file_name="results_analysis.csv",
                    mime="text/csv"
                )
                
            else:
                st.warning("⚠️ Please enter your actual results first to perform the comparison.")
                
        except Exception as e:
            st.error(f"❌ Error processing predictions file: {str(e)}")
    
    # Instructions
    with st.expander("📖 How to Use Results Checker"):
        st.write("""
        **Step 1:** Enter your actual winning numbers (7 numbers between 1-51)
        
        **Step 2:** Upload the predictions CSV or Excel file you downloaded from the Predictions page
        
        **Step 3:** Review the analysis to see:
        - How many numbers matched in each prediction
        - Which prediction performed best
        - Overall statistics across all predictions
        - Detailed comparison table with highlighted matches
        
        **Color Coding:**
        - 🟢 Green: Numbers that matched your actual results
        - ⚪ White: Numbers that didn't match
        - Numbers are highlighted to make matches easy to spot
        """)

def visualization_page():
    st.header("📊 Data Visualization")
    
    if len(st.session_state.training_data) == 0:
        st.warning("⚠️ No data available for visualization.")
        return
    
    # Convert training data to DataFrame
    training_df = pd.DataFrame(st.session_state.training_data)
    training_df.columns = [f'Position {i+1}' for i in range(7)]
    
    # Statistics
    st.subheader("📈 Training Data Statistics")
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Total Sequences", len(st.session_state.training_data))
        st.metric("Average Value", f"{training_df.values.mean():.2f}")
    
    with col2:
        st.metric("Min Value", f"{training_df.values.min():.2f}")
        st.metric("Max Value", f"{training_df.values.max():.2f}")
    
    # Distribution plots
    st.subheader("📊 Value Distributions")
    
    # Box plot
    fig_box = go.Figure()
    for i in range(7):
        fig_box.add_trace(go.Box(
            y=training_df.iloc[:, i],
            name=f'Position {i+1}'
        ))
    
    fig_box.update_layout(
        title="Value Distribution by Position",
        yaxis_title="Value",
        xaxis_title="Position"
    )
    st.plotly_chart(fig_box, use_container_width=True)
    
    # Correlation heatmap
    st.subheader("🔥 Position Correlations")
    correlation_matrix = training_df.corr()
    
    fig_heatmap = px.imshow(
        correlation_matrix,
        title="Correlation Matrix Between Positions",
        color_continuous_scale="RdBu_r",
        aspect="auto"
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Sequence trends
    st.subheader("📈 Sequence Patterns")
    
    if len(st.session_state.training_data) <= 50:  # Only show if not too many sequences
        fig_lines = go.Figure()
        
        for i, sequence in enumerate(st.session_state.training_data[:20]):  # Show first 20
            fig_lines.add_trace(go.Scatter(
                x=list(range(1, 8)),
                y=sequence,
                mode='lines+markers',
                name=f'Sequence {i+1}',
                opacity=0.7
            ))
        
        fig_lines.update_layout(
            title="First 20 Sequences Pattern",
            xaxis_title="Position",
            yaxis_title="Value"
        )
        st.plotly_chart(fig_lines, use_container_width=True)

def analyze_predictions(predictions_df, actual_results):
    """
    Analyze predictions against actual results and return statistics.
    """
    actual_set = set(actual_results)
    total_predictions = len(predictions_df)
    
    matches_per_prediction = []
    best_predictions = []
    
    for idx, row in predictions_df.iterrows():
        # Extract prediction numbers (handling multiple formats)
        prediction_numbers = []
        probabilities = []
        
        # Format 1: New format with Num_1, Prob_1, Num_2, Prob_2, etc.
        if 'Num_1' in row or any(col.startswith('Num_') for col in predictions_df.columns):
            for i in range(1, 8):
                num_col = f'Num_{i}'
                prob_col = f'Prob_{i}'
                if num_col in row:
                    prediction_numbers.append(int(row[num_col]))
                    if prob_col in row:
                        prob_str = str(row[prob_col]).replace('%', '')
                        try:
                            probabilities.append(float(prob_str))
                        except:
                            probabilities.append(0.0)
        
        # Format 2: Alternating columns (PredID, num1, prob1, num2, prob2, ...)
        elif len(predictions_df.columns) >= 15:  # At least ID + 7*(num+prob) = 15 columns
            # Skip first column (ID) and extract alternating num/prob pairs
            for i in range(1, min(15, len(predictions_df.columns)), 2):
                if i < len(predictions_df.columns):
                    try:
                        num_val = int(row.iloc[i])
                        prediction_numbers.append(num_val)
                        
                        # Get probability from next column if available
                        if i + 1 < len(predictions_df.columns):
                            prob_str = str(row.iloc[i + 1]).replace('%', '')
                            try:
                                probabilities.append(float(prob_str))
                            except:
                                probabilities.append(0.0)
                    except:
                        continue
        
        # Format 3: Legacy format - just number columns
        else:
            for col in predictions_df.columns:
                if col.startswith('col') or col.startswith('Num '):
                    try:
                        prediction_numbers.append(int(row[col]))
                    except:
                        continue
        
        if len(prediction_numbers) >= 7:
            prediction_numbers = prediction_numbers[:7]  # Take first 7
            matches = len(set(prediction_numbers) & actual_set)
            matches_per_prediction.append(matches)
            
            # Get confidence if available
            confidence = row.get('Overall_Confidence', 'N/A')
            if confidence != 'N/A' and isinstance(confidence, str) and confidence.endswith('%'):
                confidence = confidence[:-1]  # Remove % sign
            
            best_predictions.append((idx + 1, matches, prediction_numbers, confidence))
    
    # Sort by number of matches (descending)
    best_predictions.sort(key=lambda x: x[1], reverse=True)
    
    avg_matches = sum(matches_per_prediction) / len(matches_per_prediction) if matches_per_prediction else 0
    best_match = max(matches_per_prediction) if matches_per_prediction else 0
    perfect_match = any(matches == 7 for matches in matches_per_prediction)
    
    return {
        'total_predictions': total_predictions,
        'avg_matches': avg_matches,
        'best_match': best_match,
        'perfect_match': perfect_match,
        'best_predictions': best_predictions,
        'matches_per_prediction': matches_per_prediction
    }

def create_results_table(predictions_df, actual_results):
    """
    Create a detailed results table with match indicators.
    """
    actual_set = set(actual_results)
    results_data = []
    
    for idx, row in predictions_df.iterrows():
        result_row = {'Prediction': f'Prediction {idx + 1}'}
        
        # Extract prediction numbers and probabilities
        prediction_numbers = []
        prediction_probabilities = []
        
        # Format 1: New format with Num_1, Prob_1, Num_2, Prob_2, etc.
        if 'Num_1' in row or any(col.startswith('Num_') for col in predictions_df.columns):
            for i in range(1, 8):
                num_col = f'Num_{i}'
                prob_col = f'Prob_{i}'
                if num_col in row:
                    prediction_numbers.append(int(row[num_col]))
                    if prob_col in row:
                        prediction_probabilities.append(str(row[prob_col]))
                    else:
                        prediction_probabilities.append('N/A')
        
        # Format 2: Alternating columns (PredID, num1, prob1, num2, prob2, ...)
        elif len(predictions_df.columns) >= 15:  # At least ID + 7*(num+prob) = 15 columns
            # Skip first column (ID) and extract alternating num/prob pairs
            for i in range(1, min(15, len(predictions_df.columns)), 2):
                if i < len(predictions_df.columns):
                    try:
                        num_val = int(row.iloc[i])
                        prediction_numbers.append(num_val)
                        
                        # Get probability from next column if available
                        if i + 1 < len(predictions_df.columns):
                            prediction_probabilities.append(str(row.iloc[i + 1]))
                        else:
                            prediction_probabilities.append('N/A')
                    except:
                        continue
        
        # Format 3: Legacy format - just number columns
        else:
            for col in predictions_df.columns:
                if col.startswith('col') or col.startswith('Num '):
                    try:
                        prediction_numbers.append(int(row[col]))
                        prediction_probabilities.append('N/A')
                    except:
                        continue
        
        # Add numbers, probabilities, and match indicators
        matches = 0
        for i, num in enumerate(prediction_numbers[:7]):
            result_row[f'Num_{i+1}'] = num
            
            # Add probability if available
            if i < len(prediction_probabilities):
                result_row[f'Prob_{i+1}'] = prediction_probabilities[i]
            else:
                result_row[f'Prob_{i+1}'] = 'N/A'
            
            # Add match indicator
            if num in actual_set:
                result_row[f'Match_{i+1}'] = '✅'
                matches += 1
            else:
                result_row[f'Match_{i+1}'] = ''
        
        result_row['Total_Matches'] = matches
        result_row['Match_Percentage'] = f"{(matches/7)*100:.1f}%"
        
        # Add confidence if available
        confidence = row.get('Overall_Confidence', 'N/A')
        result_row['Confidence'] = confidence
        
        results_data.append(result_row)
    
    return pd.DataFrame(results_data)

def style_results_table(results_df):
    """
    Apply styling to highlight matches in the results table.
    """
    def highlight_matches(val):
        if val == '✅':
            return 'background-color: #90EE90; color: black; font-weight: bold'
        return ''
    
    def highlight_numbers(row):
        styles = [''] * len(row)
        for i in range(1, 8):
            num_col = f'Num_{i}'
            match_col = f'Match_{i}'
            if match_col in row and row[match_col] == '✅':
                num_idx = row.index.get_loc(num_col) if num_col in row.index else None
                if num_idx is not None:
                    styles[num_idx] = 'background-color: #90EE90; color: black; font-weight: bold'
        return styles
    
    # Apply styling
    styled_df = results_df.style.applymap(highlight_matches)
    styled_df = styled_df.apply(highlight_numbers, axis=1)
    
    return styled_df

def display_current_data():
    if st.session_state.training_data:
        st.subheader("📋 Current Training Data")
        
        # Display summary
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Sequences", len(st.session_state.training_data))
        with col2:
            if st.button("🗑️ Clear All Data"):
                st.session_state.training_data = []
                st.session_state.model_trained = False
                st.session_state.predictions = []
                st.success("✅ All data cleared!")
                st.rerun()
        
        # Display last few sequences
        recent_data = st.session_state.training_data[-10:]  # Show last 10
        df_display = pd.DataFrame(recent_data)
        df_display.columns = [f'Num {i+1}' for i in range(7)]
        df_display.index = [f'Row {len(st.session_state.training_data) - len(recent_data) + i + 1}' for i in range(len(recent_data))]
        
        st.write("Last 10 sequences:")
        st.dataframe(df_display, use_container_width=True)
        
        # Download current data
        full_df = pd.DataFrame(st.session_state.training_data)
        full_df.columns = [f'Num {i+1}' for i in range(7)]
        
        csv_buffer = io.StringIO()
        full_df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Download All Training Data",
            data=csv_buffer.getvalue(),
            file_name="training_data.csv",
            mime="text/csv"
        )
    else:
        st.info("ℹ️ No training data available yet.")

if __name__ == "__main__":
    main()
