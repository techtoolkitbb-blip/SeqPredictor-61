import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from ml_model import SequencePredictor
from data_handler import DataHandler
import io
import base64
import json
import trafilatura
import requests
from bs4 import BeautifulSoup
import re
from datetime import datetime, date

def create_mobile_download_link(data, filename, file_type="csv", label="📱 Download for Mobile"):
    """
    Create a mobile-friendly download link that works better on mobile devices.
    """
    if file_type == "csv":
        mime_type = "text/csv"
        if isinstance(data, pd.DataFrame):
            csv_string = data.to_csv(index=False)
        else:
            csv_string = data
    else:
        mime_type = "application/octet-stream"
        csv_string = data
    
    # Create base64 encoded download link
    b64 = base64.b64encode(csv_string.encode()).decode()
    download_url = f"data:{mime_type};base64,{b64}"
    
    # Create download link HTML
    download_link = f'''
    <div style="margin: 10px 0;">
        <a href="{download_url}" download="{filename}" 
           style="
               display: inline-block;
               padding: 0.5rem 1rem;
               background-color: #ff4b4b;
               color: white;
               text-decoration: none;
               border-radius: 0.5rem;
               font-weight: bold;
               border: none;
               cursor: pointer;
               margin-right: 10px;
           ">
           {label}
        </a>
        <small style="color: #666;">← Click to download on mobile</small>
    </div>
    '''
    
    return download_link

def debug_page_content(url):
    """
    Debug function to see what's actually on the page.
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1'
        }
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        # Use trafilatura to extract text content
        text_content = trafilatura.extract(response.content)
        
        # Parse HTML with BeautifulSoup
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Find all elements that might contain lottery data
        tables = soup.find_all('table')
        divs_with_data = soup.find_all('div', class_=re.compile(r'.*table.*|.*result.*|.*draw.*', re.I))
        spans_with_numbers = soup.find_all('span', string=re.compile(r'\d+'))
        
        debug_info = {
            'response_length': len(response.content),
            'tables_found': len(tables),
            'divs_with_data': len(divs_with_data),
            'spans_with_numbers': len(spans_with_numbers),
            'text_content_length': len(text_content) if text_content else 0,
            'text_preview': text_content[:500] if text_content else 'No text extracted',
            'html_preview': str(soup)[:1000] if soup else 'No soup'
        }
        
        return debug_info
        
    except Exception as e:
        return {'error': str(e)}

def scrape_lottery_data(from_date, to_date):
    """
    Scrape lottery numbers from the South Africa Lotto website.
    """
    try:
        # Format dates for URL
        from_date_str = from_date.strftime("%Y-%m-%d")
        to_date_str = to_date.strftime("%Y-%m-%d")
        
        # Construct URL
        url = f"https://portalseven.com/lottery/southafrica_lotto_winning_numbers.jsp?fromDate={from_date_str}&toDate={to_date_str}&viewType=3"
        
        # Send request
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1'
        }
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        # Parse HTML
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # First, try to extract readable text with trafilatura
        text_content = trafilatura.extract(response.content)
        
        # Look for lottery data tables
        tables = soup.find_all('table')
        
        if not tables:
            return [], f"No tables found. Response length: {len(response.content)}"
        
        sequences = []
        
        # Find the correct table - look for the one with lottery data structure
        lottery_table = None
        
        for table in tables:
            # Check if this table has the lottery data structure
            if hasattr(table, 'find_all'):
                rows = table.find_all('tr')
                if len(rows) < 2:  # Need at least header + 1 data row
                    continue
                
                # Look for the header row with lottery-specific content
                header_row = rows[0]
                if hasattr(header_row, 'find_all'):
                    header_cells = header_row.find_all(['th', 'td'])
                    header_text = ' '.join([cell.get_text(strip=True) if hasattr(cell, 'get_text') else str(cell) for cell in header_cells])
                else:
                    continue
            
                # Check if this looks like the lottery results table
                if any(keyword in header_text.lower() for keyword in ['draw', 'date', '#1', '#2', '#3', '#4', '#5', '#6', 'bonus']):
                    lottery_table = table
                    break
            else:
                continue
        
        if not lottery_table:
            return [], f"No lottery data table found. Found {len(tables)} tables total."
        
        # Parse the lottery table
        if hasattr(lottery_table, 'find_all'):
            rows = lottery_table.find_all('tr')
        else:
            return [], "Invalid lottery table structure"
        
        for row in rows[1:]:  # Skip header row
            if hasattr(row, 'find_all'):
                cells = row.find_all('td')
            else:
                continue
            if len(cells) < 8:  # Need date + 6 numbers + bonus
                continue
                
            try:
                numbers = []
                
                # Extract the 6 main numbers from columns 1-6 (skip date column 0)
                for i in range(1, 7):  # Columns 1-6 contain main numbers
                    if i < len(cells):
                        cell = cells[i]
                        # Look for number in <b> tag
                        if hasattr(cell, 'find'):
                            b_tag = cell.find('b')
                            if b_tag and hasattr(b_tag, 'get_text'):
                                number_text = b_tag.get_text(strip=True)
                                if number_text.isdigit():
                                    numbers.append(int(number_text))
                                    continue
                        
                        # Fallback to direct cell text
                        if hasattr(cell, 'get_text'):
                            cell_text = cell.get_text(strip=True)
                            if cell_text.isdigit():
                                numbers.append(int(cell_text))
                
                # Extract bonus number from last column (column 7)
                # Bonus is in: <button type="button" class="btn btn-danger btn-sm"><b>22</b></button>
                if len(cells) > 7:
                    bonus_cell = cells[7]
                    
                    # Look for button with bonus number
                    if hasattr(bonus_cell, 'find'):
                        button = bonus_cell.find('button')
                        if button and hasattr(button, 'find'):
                            b_tag = button.find('b')
                            if b_tag and hasattr(b_tag, 'get_text'):
                                bonus_text = b_tag.get_text(strip=True)
                                if bonus_text.isdigit():
                                    numbers.append(int(bonus_text))
                    
                    # Fallback methods for bonus
                    if len(numbers) == 6 and hasattr(bonus_cell, 'find_all'):  # Still need bonus
                        # Try any <b> tag in the cell
                        b_tags = bonus_cell.find_all('b')
                        for b_tag in b_tags:
                            bonus_text = b_tag.get_text(strip=True)
                            if bonus_text.isdigit():
                                numbers.append(int(bonus_text))
                                break
                        
                        # Last resort - extract any number from cell
                        if len(numbers) == 6:
                            bonus_numbers = re.findall(r'\d+', bonus_cell.get_text())
                            if bonus_numbers:
                                numbers.append(int(bonus_numbers[0]))
                
                # Validate we have exactly 7 numbers and they're in valid range
                if len(numbers) == 7 and all(1 <= n <= 52 for n in numbers):
                    sequences.append(numbers)
                    
            except (ValueError, IndexError, AttributeError) as e:
                continue  # Skip malformed rows
        
        if not sequences:
            # Enhanced debug information
            debug_info = f"Found {len(tables)} tables. "
            if lottery_table:
                rows = lottery_table.find_all('tr')
                debug_info += f"Lottery table has {len(rows)} rows. "
                if len(rows) > 1:
                    sample_row = rows[1]  # First data row
                    sample_cells = sample_row.find_all('td')
                    debug_info += f"Sample data row has {len(sample_cells)} cells. "
                    if sample_cells:
                        # Show structure of first few cells
                        cell_contents = []
                        for i, cell in enumerate(sample_cells[:4]):
                            cell_text = cell.get_text(strip=True)[:15]
                            cell_contents.append(f"Cell{i}: '{cell_text}'")
                        debug_info += f"Sample: {', '.join(cell_contents)}"
            
            return [], f"No lottery sequences extracted. {debug_info}"
        
        return sequences, None
        
    except requests.RequestException as e:
        return [], f"Network error: {str(e)}"
    except Exception as e:
        return [], f"Scraping error: {str(e)}"

def create_download_section(data, filename, file_type="csv", label_prefix="Download"):
    """
    Create a comprehensive download section with multiple options for mobile compatibility.
    """
    st.subheader(f"📥 {label_prefix} Options")
    
    col1, col2 = st.columns([1, 1])
    
    # Prepare data
    if isinstance(data, pd.DataFrame):
        csv_data = data.to_csv(index=False)
    else:
        csv_data = data
    
    with col1:
        st.write("**📱 Mobile-Friendly Download:**")
        # Mobile-friendly download link
        mobile_link = create_mobile_download_link(csv_data, filename, file_type, f"📱 {label_prefix}")
        st.markdown(mobile_link, unsafe_allow_html=True)
        
        # Additional mobile instructions
        with st.expander("📱 Mobile Download Instructions"):
            st.write("""
            **For Mobile Users:**
            1. **Tap the red download button** above
            2. **Choose "Save to Files"** or "Download" when prompted
            3. **Check your Downloads folder** or Files app
            
            **If download doesn't work:**
            - Try using the "Copy Data" option →
            - Paste into Notes app, then save as file
            - Or email yourself the data using the copy option
            """)
    
    with col2:
        st.write("**💻 Traditional Download:**")
        # Traditional Streamlit download button for desktop
        st.download_button(
            label=f"💻 {label_prefix} (Desktop)",
            data=csv_data,
            file_name=filename,
            mime="text/csv" if file_type == "csv" else "application/octet-stream"
        )
        
        # Copy to clipboard option
        st.write("**📋 Copy to Clipboard:**")
        if st.button(f"📋 Copy {label_prefix} Data", key=f"copy_{filename}"):
            # Display data for copying
            st.text_area(
                "Copy this data (Select All + Copy):",
                value=csv_data,
                height=200,
                key=f"copy_area_{filename}"
            )
            st.success("✅ Data displayed above - select all text and copy!")
            st.info("💡 Tip: After copying, paste into Notes app or email to save")

def main():
    st.title("🔢 7-Number Sequence ML Predictor")
    st.write("Train machine learning models on 7-number sequences and generate predictions")
    
    # Initialize session state
    if 'data_handler' not in st.session_state:
        st.session_state.data_handler = DataHandler()
    if 'model' not in st.session_state:
        st.session_state.model = SequencePredictor()
        # Sync with database on initialization
        st.session_state.model.sync_with_database()
    if 'training_data' not in st.session_state:
        # Load training data from database if available
        if st.session_state.model.continuous_learning_enabled:
            db_sequences = st.session_state.model.db.get_all_training_sequences()
            st.session_state.training_data = db_sequences if db_sequences else []
        else:
            st.session_state.training_data = []
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    if 'predictions' not in st.session_state:
        st.session_state.predictions = []
    
    # Sidebar for navigation
    st.sidebar.title("🔢 ML Predictor")
    st.sidebar.markdown("---")
    
    # Simple navigation buttons
    if st.sidebar.button("📝 Data Entry", use_container_width=True):
        st.session_state.current_page = "Data Entry"
    if st.sidebar.button("📁 Data Upload", use_container_width=True):
        st.session_state.current_page = "Data Upload"
    if st.sidebar.button("🤖 Model Training", use_container_width=True):
        st.session_state.current_page = "Model Training"
    if st.sidebar.button("🎓 Supervised Learning", use_container_width=True):
        st.session_state.current_page = "Supervised Learning"
    if st.sidebar.button("🧠 Reinforcement Learning", use_container_width=True):
        st.session_state.current_page = "Reinforcement Learning"
    if st.sidebar.button("🔮 Predictions", use_container_width=True):
        st.session_state.current_page = "Predictions"
    if st.sidebar.button("🎯 Results Checker", use_container_width=True):
        st.session_state.current_page = "Results Checker"
    if st.sidebar.button("📊 Retraining Monitor", use_container_width=True):
        st.session_state.current_page = "Retraining Monitor"
    if st.sidebar.button("📈 Data Visualization", use_container_width=True):
        st.session_state.current_page = "Data Visualization"
    if st.sidebar.button("🔄 Continuous Learning", use_container_width=True):
        st.session_state.current_page = "Continuous Learning"
    
    # Initialize current page if not set
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "Data Entry"
    
    page = st.session_state.current_page
    
    if page == "Data Entry":
        data_entry_page()
    elif page == "Data Upload":
        data_upload_page()
    elif page == "Model Training":
        model_training_page()
    elif page == "Supervised Learning":
        supervised_learning_page()
    elif page == "Reinforcement Learning":
        reinforcement_learning_page()
    elif page == "Predictions":
        predictions_page()
    elif page == "Results Checker":
        results_checker_page()
    elif page == "Retraining Monitor":
        retraining_monitor_page()
    elif page == "Data Visualization":
        visualization_page()
    elif page == "Continuous Learning":
        continuous_learning_page()

def data_entry_page():
    st.header("📝 Manual Data Entry")
    
    st.write("Enter 7 numbers for each sequence (separated by commas or spaces)")
    st.info("📋 Numbers should be between 1 and 52 for optimal predictions")
    
    # Manual data entry
    with st.form("data_entry_form"):
        sequence_input = st.text_input(
            "Enter 7 numbers:",
            placeholder="e.g., 7, 12, 23, 31, 42, 48, 52 or 5 15 25 35 45 50 2"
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
            placeholder="7, 12, 23, 31, 42, 48, 52\n5, 15, 25, 35, 45, 50, 2\n3, 18, 29, 33, 41, 47, 49\n...",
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
                # Save to database if available
                if st.session_state.model.continuous_learning_enabled:
                    new_sequences = st.session_state.training_data[-added_count:]
                    saved_count = st.session_state.model.save_training_data_to_db(new_sequences, 'manual_entry')
                    st.success(f"✅ Added {added_count} sequences")
                    if saved_count > 0:
                        st.info(f"💾 Saved {saved_count} new sequences to database")
                else:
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
                    
                    # Save to database if available
                    if st.session_state.model.continuous_learning_enabled:
                        saved_count = st.session_state.model.save_training_data_to_db(processed_data, 'csv_upload')
                        st.success(f"✅ Successfully added {len(processed_data)} sequences from CSV")
                        if saved_count > 0:
                            st.info(f"💾 Saved {saved_count} new sequences to database")
                    else:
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
        'col7': [52, 2, 49]
    })
    
    st.dataframe(sample_data)
    
    # Mobile-friendly download section for sample CSV
    create_download_section(
        data=sample_data,
        filename="sample_sequences.csv",
        file_type="csv",
        label_prefix="Sample CSV"
    )
    
    # Web scraping section
    st.subheader("🌐 Auto-Scrape Lottery Data")
    st.write("Automatically fetch historical lottery numbers from South Africa Lotto")
    
    with st.form("web_scraping_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            from_date = st.date_input(
                "From Date:",
                value=date(2020, 1, 1),
                help="Start date for data scraping"
            )
        
        with col2:
            to_date = st.date_input(
                "To Date:",
                value=date.today(),
                help="End date for data scraping"
            )
        
        col1, col2 = st.columns(2)
        with col1:
            scrape_submitted = st.form_submit_button("🌐 Scrape Lottery Data", type="primary")
        with col2:
            debug_submitted = st.form_submit_button("🔍 Debug Page Content", type="secondary")
        
        if scrape_submitted:
            if from_date > to_date:
                st.error("❌ From date cannot be after to date")
            else:
                with st.spinner("Scraping lottery data... This may take a moment"):
                    scraped_sequences, error = scrape_lottery_data(from_date, to_date)
                    
                    if error:
                        st.error(f"❌ Error scraping data: {error}")
                    elif not scraped_sequences:
                        st.warning("⚠️ No lottery data found for the selected date range")
                    else:
                        # Add scraped data to training data
                        initial_count = len(st.session_state.training_data)
                        st.session_state.training_data.extend(scraped_sequences)
                        
                        st.success(f"✅ Successfully scraped {len(scraped_sequences)} lottery sequences!")
                        st.info(f"📊 Total training data: {initial_count} + {len(scraped_sequences)} = {len(st.session_state.training_data)} sequences")
                        
                        # Show preview of scraped data
                        if scraped_sequences:
                            st.subheader("📋 Preview of Scraped Data (Last 10)")
                            preview_df = pd.DataFrame(scraped_sequences[-10:])
                            preview_df.columns = [f'Num {i+1}' for i in range(6)] + ['Bonus']
                            st.dataframe(preview_df, use_container_width=True)
                        
                        st.rerun()
        
        if debug_submitted:
            if from_date > to_date:
                st.error("❌ From date cannot be after to date")
            else:
                with st.spinner("Debugging page content..."):
                    from_date_str = from_date.strftime("%Y-%m-%d")
                    to_date_str = to_date.strftime("%Y-%m-%d")
                    url = f"https://portalseven.com/lottery/southafrica_lotto_winning_numbers.jsp?fromDate={from_date_str}&toDate={to_date_str}&viewType=3"
                    
                    debug_info = debug_page_content(url)
                    
                    st.subheader("🔍 Debug Information")
                    st.json(debug_info)
                    
                    if 'text_preview' in debug_info:
                        st.subheader("📄 Text Content Preview")
                        st.text_area("Extracted text from page:", debug_info['text_preview'], height=200)
                    
                    if 'html_preview' in debug_info:
                        st.subheader("🌐 HTML Preview")
                        st.text_area("Raw HTML from page:", debug_info['html_preview'], height=200)
    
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
            max_value=80,
            value=20,
            help="Percentage of data to use for testing"
        )
    
    # Initialize enhanced default parameters with higher limits
    # Neural Network defaults
    default_hidden_layers = (500, 400, 300)  # Enhanced default architecture
    default_max_iterations = 5000  # Higher default epochs
    default_learning_rate = 0.001
    default_solver = "adam"
    default_activation = "relu"
    default_alpha = 0.0001
    default_early_stopping_patience = 30  # More patience for convergence
    
    # Random Forest defaults
    default_n_estimators = 200
    default_max_depth = 15
    
    # SVR defaults
    default_kernel = "rbf"
    default_C = 1.0
    
    # Override defaults based on selected model type
    if model_type == "Neural Network":
        pass  # Neural Network defaults already set above
    elif model_type == "Random Forest":
        pass  # Random Forest defaults already set above
    else:  # SVR
        pass  # SVR defaults already set above

    # Advanced parameters with detailed explanations
    with st.expander("🧠 Advanced Parameters - Understanding How Each Setting Affects Predictions"):
        if model_type == "Neural Network":
            st.markdown("### 🚀 Neural Network Configuration")
            st.info("Neural networks learn complex patterns by passing data through layers of interconnected neurons. Each parameter below controls how the network learns and makes predictions.")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### 🏗️ Network Architecture")
                st.write("**How it affects predictions:** Larger networks can learn more complex patterns but need more data and time to train.")
                
                # Determine default architecture selection based on current default_hidden_layers
                if default_hidden_layers == (300, 200, 100):
                    arch_default = 0
                elif default_hidden_layers == (500, 300, 200):
                    arch_default = 1
                elif default_hidden_layers == (500, 400, 300):  # New enhanced default
                    arch_default = 1
                elif default_hidden_layers == (800, 500, 300):
                    arch_default = 2
                elif default_hidden_layers == (1200, 800, 400):
                    arch_default = 3
                else:
                    arch_default = 4
                
                architecture = st.selectbox(
                    "Network Architecture:", 
                    ["Large (300-200-100)", "Extra Large (500-300-200)", "Mega (800-500-300)", "Ultra (1200-800-400)", "Custom"],
                    index=arch_default,
                    help="Number of neurons in each layer. More neurons = more learning capacity but slower training."
                )
                
                if architecture == "Custom":
                    st.write("💡 **Advanced Training:** High neuron counts enable complex pattern learning from validation data.")
                    layer1 = st.slider("Layer 1 Neurons", 50, 2000, default_hidden_layers[0], help="First layer processes raw input. More neurons = more initial pattern detection.")
                    layer2 = st.slider("Layer 2 Neurons", 50, 1500, default_hidden_layers[1], help="Middle layer combines patterns. Should be smaller than first layer.")
                    layer3 = st.slider("Layer 3 Neurons", 50, 1000, default_hidden_layers[2], help="Final layer prepares output. Should be smallest.")
                    hidden_layers = (layer1, layer2, layer3)
                elif architecture == "Large (300-200-100)":
                    hidden_layers = (300, 200, 100)
                    st.write("✅ **Good for:** Most datasets with 50-500 sequences")
                elif architecture == "Extra Large (500-300-200)":
                    hidden_layers = (500, 300, 200)
                    st.write("✅ **Good for:** Large datasets with 500+ sequences")
                elif architecture == "Mega (800-500-300)":
                    hidden_layers = (800, 500, 300)
                    st.write("✅ **Good for:** Very large datasets with 1000+ sequences")
                else:  # Ultra
                    hidden_layers = (1200, 800, 400)
                    st.write("✅ **Good for:** Maximum capacity with 2000+ sequences and validation data")
                
                st.markdown("#### ⏱️ Training Control")
                max_iterations = st.slider("Max Epochs", 500, 10000, default_max_iterations, 
                    help="How many times the network sees the data. More epochs = better learning but longer training time.")
                st.write("💡 **Enhanced Training:** High epoch counts with validation data enable continuous learning improvements.")
                
                # Find index for learning rate
                lr_options = [0.0001, 0.001, 0.01]
                lr_index = lr_options.index(default_learning_rate) if default_learning_rate in lr_options else 1
                
                learning_rate = st.selectbox("Learning Rate", lr_options, index=lr_index,
                    help="How fast the network learns from mistakes.")
                if learning_rate == 0.001:
                    st.write("✅ **Recommended:** Balanced learning speed")
                elif learning_rate == 0.0001:
                    st.write("🐌 **Slow learning:** More stable but takes longer")
                else:
                    st.write("🏃 **Fast learning:** Quicker but might miss optimal patterns")
            
            with col2:
                st.markdown("#### 🎯 Learning Strategy")
                
                # Find index for solver
                solver_options = ["adam", "lbfgs", "sgd"]
                solver_index = solver_options.index(default_solver) if default_solver in solver_options else 0
                
                solver = st.selectbox("Optimizer", solver_options, index=solver_index,
                    help="Algorithm used to adjust the network during learning.")
                if solver == "adam":
                    st.write("✅ **Best choice:** Adapts learning speed automatically, works well for most cases")
                elif solver == "lbfgs":
                    st.write("🎯 **Good for small datasets:** Very precise but uses more memory")
                else:
                    st.write("⚡ **Basic option:** Simple but requires careful tuning")
                
                # Find index for activation
                activation_options = ["relu", "tanh", "logistic"]
                activation_index = activation_options.index(default_activation) if default_activation in activation_options else 0
                
                activation = st.selectbox("Activation Function", activation_options, index=activation_index,
                    help="How neurons process information.")
                if activation == "relu":
                    st.write("✅ **Recommended:** Fast and effective for most patterns")
                elif activation == "tanh":
                    st.write("🔄 **Alternative:** Good for data with negative values")
                else:
                    st.write("📊 **Classic:** Smooth but can be slow to learn")
                
                st.markdown("#### 🛡️ Overfitting Prevention")
                
                # Find index for alpha
                alpha_options = [0.00001, 0.0001, 0.001]
                alpha_index = alpha_options.index(default_alpha) if default_alpha in alpha_options else 1
                
                alpha = st.selectbox("L2 Regularization", alpha_options, index=alpha_index,
                    help="Prevents the model from memorizing training data instead of learning patterns.")
                if alpha == 0.0001:
                    st.write("✅ **Balanced:** Good prevention without restricting learning")
                elif alpha == 0.00001:
                    st.write("🎯 **Light:** Minimal restriction, allows complex learning")
                else:
                    st.write("🛡️ **Strong:** Heavy restriction, simpler patterns only")
                
                early_stopping_patience = st.slider("Early Stopping Patience", 10, 500, default_early_stopping_patience,
                    help="How many iterations to wait without improvement before stopping.")
                st.write("💡 **Effect:** Lower values stop training sooner, higher values allow more time to find better patterns.")
                
        elif model_type == "Random Forest":
            st.markdown("### 🌲 Random Forest Configuration")
            st.info("Random Forest creates many decision trees and combines their predictions. It's excellent for finding clear patterns and rules.")
            
            col1, col2 = st.columns(2)
            with col1:
                n_estimators = st.slider("Number of Trees", 10, 500, default_n_estimators,
                    help="How many decision trees to create. More trees = more stable predictions.")
                st.write("💡 **Effect:** More trees improve accuracy and stability but increase training time.")
                if n_estimators < 100:
                    st.warning("⚠️ Consider using 100+ trees for better stability")
                elif n_estimators > 300:
                    st.info("ℹ️ High number of trees - will be very stable but slower")
                else:
                    st.success("✅ Good balance of accuracy and speed")
            
            with col2:
                max_depth = st.slider("Max Depth", 3, 30, default_max_depth,
                    help="How deep each tree can grow. Deeper trees can learn more complex patterns.")
                st.write("💡 **Effect:** Deeper trees learn more details but might memorize training data.")
                if max_depth < 10:
                    st.info("🌱 Shallow trees - simple patterns only")
                elif max_depth > 20:
                    st.warning("🌳 Very deep trees - might overfit to training data")
                else:
                    st.success("✅ Good depth for learning complex patterns")
                    
        else:  # SVR
            st.markdown("### 📐 Support Vector Regression Configuration")
            st.info("SVR finds the best line/curve that fits through your data points. It's great for smooth, continuous patterns.")
            
            col1, col2 = st.columns(2)
            with col1:
                # Find index for kernel
                kernel_options = ["rbf", "linear", "poly"]
                kernel_index = kernel_options.index(default_kernel) if default_kernel in kernel_options else 0
                
                kernel = st.selectbox("Kernel", kernel_options, index=kernel_index,
                    help="Shape of the pattern SVR looks for in your data.")
                if kernel == "rbf":
                    st.write("✅ **Recommended:** Finds curved, non-linear patterns (most lottery data)")
                elif kernel == "linear":
                    st.write("📏 **Simple:** Only finds straight-line patterns")
                else:
                    st.write("🌊 **Complex:** Finds polynomial curve patterns")
            
            with col2:
                C = st.slider("Regularization (C)", 0.1, 10.0, default_C,
                    help="How strictly to fit the training data.")
                st.write("💡 **Effect:** Higher C fits training data more closely, lower C creates smoother predictions.")
                if C < 1.0:
                    st.info("🎯 Conservative - smoother, more general predictions")
                elif C > 5.0:
                    st.warning("⚠️ Aggressive - might memorize training data")
                else:
                    st.success("✅ Balanced approach")

    # Initialize all variables to defaults first, then override in expander
    # Neural Network variables
    hidden_layers = default_hidden_layers
    max_iterations = default_max_iterations
    learning_rate = default_learning_rate
    solver = default_solver
    activation = default_activation
    alpha = default_alpha
    early_stopping_patience = default_early_stopping_patience
    
    # Random Forest variables
    n_estimators = default_n_estimators
    max_depth = default_max_depth
    
    # SVR variables
    kernel = default_kernel
    C = default_C

    if st.button("🚀 Train Model", type="primary"):
        # Create containers for progress and results
        progress_container = st.container()
        results_container = st.container()
        
        with progress_container:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
        # Progress callback function
        def update_progress(message, percent):
            progress_bar.progress(percent)
            status_text.text(f"🔄 {message}")
        
        try:
            # Prepare training parameters
            params = {}
            if model_type == "Neural Network":
                params = {
                    "hidden_layer_sizes": hidden_layers,
                    "max_iter": max_iterations,
                    "learning_rate_init": learning_rate,
                    "solver": solver,
                    "activation": activation,
                    "alpha": alpha,
                    "n_iter_no_change": early_stopping_patience
                }
            elif model_type == "Random Forest":
                params = {"n_estimators": n_estimators, "max_depth": max_depth}
            else:  # SVR
                params = {"kernel": kernel, "C": C}
            
            # Train the model with progress tracking
            results = st.session_state.model.train(
                st.session_state.training_data,
                model_type=model_type,
                test_size=test_size/100,
                progress_callback=update_progress,
                **params
            )
            
            # Complete progress
            progress_bar.progress(100)
            status_text.text("✅ Training completed!")
            st.session_state.model_trained = True
            
            # Clear progress after a moment and show results
            import time
            time.sleep(1)
            progress_container.empty()
            
            with results_container:
                st.success("🎉 Model training completed successfully!")
                
                # Training Overview
                st.subheader("📊 Training Overview")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Training Time", f"{results['training_time']:.2f}s")
                with col2:
                    st.metric("Total Samples", f"{results['data_split']['total_samples']:,}")
                with col3:
                    st.metric("Training Samples", f"{results['data_split']['training_samples']:,}")
                with col4:
                    st.metric("Test Samples", f"{results['data_split']['test_samples']:,}")
                
                # Performance Metrics
                st.subheader("🎯 Model Performance")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        "Training Score", 
                        f"{results['train_score']:.4f}",
                        help="How well the model fits the training data (0-1, higher is better)"
                    )
                with col2:
                    st.metric(
                        "Test Score", 
                        f"{results['test_score']:.4f}",
                        help="How well the model generalizes to new data (0-1, higher is better)"
                    )
                with col3:
                    st.metric(
                        "Mean Absolute Error", 
                        f"{results['mae']:.4f}",
                        help="Average prediction error (lower is better)"
                    )
                
                # Model Configuration Details
                st.subheader("⚙️ Model Configuration")
                with st.expander("📋 Configuration Details", expanded=False):
                    # Show parameters that were requested vs actually used
                    if 'model_config' in results:
                        model_config = results['model_config']
                        
                        st.subheader("🎯 Parameters You Requested")
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write("**Model Type:**", model_type)
                            st.write("**Test Set Size:**", f"{results['data_split']['test_percentage']:.1f}%")
                            
                            if model_type == "Neural Network":
                                st.write("**Architecture:**", str(hidden_layers))
                                st.write("**Max Iterations:**", max_iterations)
                                st.write("**Learning Rate:**", learning_rate)
                                
                        with col2:
                            if model_type == "Neural Network":
                                st.write("**Optimizer:**", solver)
                                st.write("**Activation:**", activation)
                                st.write("**Regularization:**", alpha)
                                st.write("**Early Stopping Patience:**", early_stopping_patience)
                            elif model_type == "Random Forest":
                                st.write("**Number of Trees:**", n_estimators)
                                st.write("**Max Depth:**", max_depth)
                            else:  # SVR
                                st.write("**Kernel:**", kernel)
                                st.write("**Regularization (C):**", C)
                        
                        # Show actual parameters if available
                        if 'actual_model_params' in model_config and model_config['actual_model_params']:
                            st.markdown("---")
                            st.subheader("✅ Actual Parameters Applied by Model")
                            actual_params = model_config['actual_model_params']
                            
                            # Key parameters to show
                            key_params = ['hidden_layer_sizes', 'max_iter', 'learning_rate_init', 
                                        'alpha', 'solver', 'activation', 'n_iter_no_change']
                            
                            param_col1, param_col2 = st.columns(2)
                            for i, param in enumerate(key_params):
                                if param in actual_params:
                                    with param_col1 if i % 2 == 0 else param_col2:
                                        st.write(f"**{param}:**", actual_params[param])
                            
                            # Show parameters received for debugging
                            if 'parameters_received' in model_config:
                                with st.expander("🔧 Debug: Parameters Received", expanded=False):
                                    st.json(model_config['parameters_received'])
                    
                    else:
                        # Fallback to old display
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write("**Model Type:**", model_type)
                            st.write("**Test Set Size:**", f"{results['data_split']['test_percentage']:.1f}%")
                            
                            if model_type == "Neural Network":
                                st.write("**Architecture:**", str(hidden_layers))
                                st.write("**Max Iterations:**", max_iterations)
                                st.write("**Learning Rate:**", learning_rate)
                                
                        with col2:
                            if model_type == "Neural Network":
                                st.write("**Optimizer:**", solver)
                                st.write("**Activation:**", activation)
                                st.write("**Regularization:**", alpha)
                                st.write("**Early Stopping Patience:**", early_stopping_patience)
                            elif model_type == "Random Forest":
                                st.write("**Number of Trees:**", n_estimators)
                                st.write("**Max Depth:**", max_depth)
                            else:  # SVR
                                st.write("**Kernel:**", kernel)
                                st.write("**Regularization (C):**", C)
                
                # Pattern Analysis
                if 'sequence_analysis' in results:
                    analysis = results['sequence_analysis']
                    st.subheader("🔍 What the Model Learned")
                    
                    # Data Overview
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Unique Numbers Found", analysis['unique_numbers'])
                    with col2:
                        st.metric("Number Range", f"{analysis['number_range']['min']}-{analysis['number_range']['max']}")
                    with col3:
                        st.metric("Average Number", f"{analysis['number_range']['mean']:.1f}")
                    
                    # Pattern Insights
                    with st.expander("🧠 Pattern Analysis", expanded=True):
                        patterns = analysis['patterns']
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.subheader("📈 Discovered Patterns")
                            st.write(f"**Consecutive Number Pairs:** {patterns['consecutive_pairs']['count']} pairs ({patterns['consecutive_pairs']['percentage']:.1f}%)")
                            st.write(f"**Even Numbers:** {patterns['even_odd_distribution']['even_percentage']:.1f}%")
                            st.write(f"**Odd Numbers:** {patterns['even_odd_distribution']['odd_percentage']:.1f}%")
                            
                        with col2:
                            st.subheader("📏 Number Spacing")
                            gaps = patterns['number_gaps']
                            st.write(f"**Average Gap:** {gaps['average_gap']:.1f}")
                            st.write(f"**Largest Gap:** {gaps['max_gap']}")
                            st.write(f"**Smallest Gap:** {gaps['min_gap']}")
                    
                    # Position Analysis
                    with st.expander("📍 Position-wise Learning", expanded=False):
                        st.write("**What the model learned about each position:**")
                        
                        pos_data = []
                        for pos_key, pos_stats in analysis['position_stats'].items():
                            pos_num = pos_key.split('_')[1]
                            pos_data.append({
                                'Position': f'Position {pos_num}',
                                'Average': f"{pos_stats['mean']:.1f}",
                                'Range': f"{pos_stats['min']}-{pos_stats['max']}",
                                'Most Common': pos_stats['most_common'],
                                'Variability': f"{pos_stats['std']:.1f}"
                            })
                        
                        pos_df = pd.DataFrame(pos_data)
                        st.dataframe(pos_df, use_container_width=True)
                
                # Feature importance (if available)
                if 'feature_importance' in results:
                    st.subheader("📊 Position Importance")
                    st.write("Shows which number positions the model considers most important for making predictions:")
                    
                    importance_df = pd.DataFrame({
                        'Position': [f'Position {i+1}' for i in range(7)],
                        'Importance': results['feature_importance']
                    })
                    
                    fig = px.bar(
                        importance_df, 
                        x='Position', 
                        y='Importance',
                        title="How Important Each Position Is for Predictions",
                        color='Importance',
                        color_continuous_scale='viridis'
                    )
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Learning Summary
                st.subheader("🎓 Learning Summary")
                learning_insights = []
                
                if 'sequence_analysis' in results:
                    analysis = results['sequence_analysis']
                    
                    # Generate insights based on patterns
                    if analysis['patterns']['consecutive_pairs']['percentage'] > 20:
                        learning_insights.append("🔗 Found significant consecutive number patterns - model will look for number sequences")
                    
                    if analysis['patterns']['even_odd_distribution']['even_percentage'] > 60:
                        learning_insights.append("📊 Detected preference for even numbers in the data")
                    elif analysis['patterns']['even_odd_distribution']['odd_percentage'] > 60:
                        learning_insights.append("📊 Detected preference for odd numbers in the data")
                    else:
                        learning_insights.append("⚖️ Found balanced even/odd distribution")
                    
                    if analysis['patterns']['number_gaps']['average_gap'] > 10:
                        learning_insights.append("📏 Learned that numbers tend to be spread far apart")
                    elif analysis['patterns']['number_gaps']['average_gap'] < 5:
                        learning_insights.append("📏 Learned that numbers tend to be close together")
                    
                    # Performance insights
                    if results['test_score'] > 0.8:
                        learning_insights.append("🎯 Excellent learning performance - model found strong patterns")
                    elif results['test_score'] > 0.6:
                        learning_insights.append("✅ Good learning performance - model identified useful patterns")
                    elif results['test_score'] > 0.4:
                        learning_insights.append("📚 Moderate learning - may need more data or parameter tuning")
                    else:
                        learning_insights.append("🔄 Limited pattern recognition - consider different parameters or more data")
                
                for insight in learning_insights:
                    st.write(f"• {insight}")
                
                st.info("💡 **Next Steps:** Use the Predictions page to generate numbers based on these learned patterns, or check the Results Checker to validate predictions against actual outcomes.")
                
        except Exception as e:
            progress_container.empty()
            st.error(f"❌ Error training model: {str(e)}")

def predictions_page():
    st.header("🔮 Generate Predictions")
    
    if not st.session_state.model_trained:
        st.warning("⚠️ Please train a model first before generating predictions.")
        return
    
    # Enhanced Model Status Display
    if st.session_state.model and hasattr(st.session_state.model, 'model_version'):
        model_version = getattr(st.session_state.model, 'model_version', 1)
        retraining_cycles = getattr(st.session_state.model, 'retraining_cycles', 0)
        validation_count = len(getattr(st.session_state.model, 'validation_data', []))
        
        if model_version > 1 or retraining_cycles > 0:
            st.success(f"🚀 **Enhanced Model Active** - v{model_version} | {retraining_cycles} retraining cycles | {validation_count} validation entries")
            st.info("✨ This model has been improved through validation data learning and will generate more accurate predictions!")
        else:
            st.info(f"🤖 **Base Model** - v{model_version} | Ready for validation data learning to improve accuracy")
    
    st.info("🎯 All predictions will be unique integers between 1 and 52 (no duplicates in each sequence). Model generates 7 numbers and highlights the 6 most probable ones. Each position has minimum 25% confidence.")
    
    # CONTROLS AND SUMMARY AT THE TOP
    st.subheader("🎯 Prediction Controls")
    
    col1, col2, col3 = st.columns([2, 1, 1])
    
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
    
    with col3:
        if st.session_state.predictions:
            if st.button("🗑️ Clear All", help="Clear all generated predictions"):
                st.session_state.predictions = []
                st.rerun()
    
    # PREDICTION SUMMARY STATISTICS AT THE TOP
    if st.session_state.predictions:
        st.subheader("📊 Prediction Summary")
        
        if st.session_state.model and hasattr(st.session_state.model, 'get_prediction_summary'):
            summary_stats = st.session_state.model.get_prediction_summary(st.session_state.predictions)
            
            if summary_stats:
                # Overview metrics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Predictions", summary_stats['total_predictions'])
                
                with col2:
                    st.metric("Unique Numbers Used", summary_stats['unique_numbers_used'])
                
                with col3:
                    st.metric("Number Range", "1-52")
                
                with col4:
                    # Calculate average confidence across all predictions
                    total_confidence = 0
                    count = 0
                    for pred in st.session_state.predictions:
                        if isinstance(pred, dict) and 'overall_confidence' in pred:
                            total_confidence += pred['overall_confidence']
                            count += 1
                    avg_confidence = round(total_confidence / count, 1) if count > 0 else 0
                    st.metric("Avg Confidence", f"{avg_confidence}%")
                
                # Most occurring and highest probability numbers
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("🔥 Most Occurring Numbers")
                    if summary_stats['most_occurring']:
                        most_occurring_df = pd.DataFrame(
                            summary_stats['most_occurring'][:5]  # Show top 5
                        )
                        most_occurring_df.columns = ['Number', 'Occurrences']
                        most_occurring_df['Percentage'] = round(
                            (most_occurring_df['Occurrences'] / summary_stats['total_predictions']) * 100, 1
                        )
                        st.dataframe(most_occurring_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("No data available")
                
                with col2:
                    st.subheader("⭐ Highest Avg Probability")
                    if summary_stats['highest_probability']:
                        highest_prob_df = pd.DataFrame(
                            summary_stats['highest_probability'][:5]  # Show top 5
                        )
                        highest_prob_df.columns = ['Number', 'Avg Probability (%)']
                        st.dataframe(highest_prob_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("No data available")
    
        # Summary table for download
        if st.session_state.predictions:
            with st.expander("📋 Download Summary Table", expanded=False):
                summary_data = []
                for idx, pred in enumerate(st.session_state.predictions):
                    if isinstance(pred, dict) and 'all_7_numbers' in pred:
                        all_7_numbers = pred['all_7_numbers']
                        all_7_probabilities = pred['all_7_probabilities']
                        top_6_numbers = pred['numbers']
                        confidence = pred['overall_confidence']
                        
                        summary_data.append({
                            'Prediction_ID': f'Prediction_{idx + 1}',
                            'Pos_1': all_7_numbers[0] if len(all_7_numbers) > 0 else '',
                            'Pos_2': all_7_numbers[1] if len(all_7_numbers) > 1 else '',
                            'Pos_3': all_7_numbers[2] if len(all_7_numbers) > 2 else '',
                            'Pos_4': all_7_numbers[3] if len(all_7_numbers) > 3 else '',
                            'Pos_5': all_7_numbers[4] if len(all_7_numbers) > 4 else '',
                            'Pos_6': all_7_numbers[5] if len(all_7_numbers) > 5 else '',
                            'Pos_7': all_7_numbers[6] if len(all_7_numbers) > 6 else '',
                            'Top_6_Numbers': ', '.join(map(str, top_6_numbers)),
                            'Avg_Confidence': f"{confidence}%"
                        })
                    elif isinstance(pred, list) and len(pred) == 7:
                        summary_data.append({
                            'Prediction_ID': f'Prediction_{idx + 1}',
                            'Pos_1': pred[0],
                            'Pos_2': pred[1],
                            'Pos_3': pred[2],
                            'Pos_4': pred[3],
                            'Pos_5': pred[4],
                            'Pos_6': pred[5],
                            'Pos_7': pred[6],
                            'Top_6_Numbers': ', '.join(map(str, pred[:6])),
                            'Avg_Confidence': 'N/A'
                        })
                
                if summary_data:
                    summary_df = pd.DataFrame(summary_data)
                    st.dataframe(summary_df, use_container_width=True)
                    
                    # Download options
                    csv_data = summary_df.to_csv(index=False)
                    st.download_button(
                        label="📁 Download as CSV",
                        data=csv_data,
                        file_name="predictions_summary.csv",
                        mime="text/csv"
                    )
    
    # UNDERSTANDING PROBABILITIES SECTION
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
        
        The model generates 7 numbers with minimum 25% confidence, then highlights the 6 highest probability ones. All sequences show 7 unique numbers with the top 6 highlighted.
        """)
    
    # INDIVIDUAL PREDICTIONS AT THE BOTTOM
    if st.session_state.predictions:
        st.markdown("---")
        st.subheader("📈 Individual Predictions Details")
        st.write(f"Showing {len(st.session_state.predictions)} predictions with detailed probability information:")
        
        # Create a more detailed display
        for idx, pred in enumerate(st.session_state.predictions):
            with st.container():
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.write(f"**Prediction {idx + 1}**")
                
                with col2:
                    # Add button to copy this prediction
                    if isinstance(pred, dict) and 'all_7_numbers' in pred:
                        numbers_str = ', '.join(map(str, pred['all_7_numbers']))
                        if st.button(f"📋 Copy", key=f"copy_{idx}", help=f"Copy: {numbers_str}"):
                            st.info(f"Numbers to copy: {numbers_str}")
                
                # Check if this is new format with probabilities
                if isinstance(pred, dict) and 'all_7_numbers' in pred:
                    all_7_numbers = pred['all_7_numbers']
                    all_7_probabilities = pred['all_7_probabilities']
                    top_6_numbers = pred['numbers']
                    confidence = pred['overall_confidence']
                    
                    # Display all 7 numbers with highlighting for top 6
                    # Create highlighted display
                    number_display = []
                    for i, (num, prob) in enumerate(zip(all_7_numbers, all_7_probabilities)):
                        if num in top_6_numbers:
                            # Highlight top 6 most probable
                            number_display.append(f":green[**{num}** ({prob}%)]")
                        else:
                            # Regular display for 7th number
                            number_display.append(f"{num} ({prob}%)")
                    
                    st.markdown("**Numbers:** " + " • ".join(number_display))
                    
                    col1, col2, col3 = st.columns([2, 1, 1])
                    
                    with col1:
                        st.info("🎯 **Green numbers** are the 6 most probable")
                    
                    with col2:
                        st.metric("Confidence", f"{confidence}%", help="Average confidence of top 6 numbers")
                    
                    with col3:
                        # Show unique validation
                        if pred.get('unique_numbers', True):
                            st.success("✅ Unique")
                        else:
                            st.warning("⚠️ Duplicates")
                    
                    # Expandable details for this prediction
                    with st.expander(f"📊 Detailed Breakdown - Prediction {idx + 1}", expanded=False):
                        detail_df = pd.DataFrame({
                            'Position': [f'Pos {i+1}' for i in range(7)],
                            'Number': all_7_numbers,
                            'Probability': [f"{prob}%" for prob in all_7_probabilities],
                            'Status': ['⭐ Top 6' if num in top_6_numbers else '• Lower' for num in all_7_numbers]
                        })
                        st.dataframe(detail_df, use_container_width=True, hide_index=True)
                        
                        # Additional stats for this prediction
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            even_count = len([n for n in all_7_numbers if n % 2 == 0])
                            st.write(f"**Even numbers:** {even_count}/7")
                        with col2:
                            number_range = max(all_7_numbers) - min(all_7_numbers)
                            st.write(f"**Range:** {number_range}")
                        with col3:
                            avg_number = round(sum(all_7_numbers) / 7, 1)
                            st.write(f"**Average:** {avg_number}")
                    
                else:
                    # Legacy format - just numbers
                    if isinstance(pred, list) and len(pred) == 7:
                        numbers_str = " - ".join([str(num) for num in pred])
                        st.write(f"**Numbers:** {numbers_str}")
                        st.info("⚠️ No probability data available for this prediction")
                
                st.divider()

def results_checker_page():
    st.header("🎯 Supervised Retraining & Results Checker")
    
    st.write("🔄 **Continuous Learning System**: Compare predictions with actual results to create a feedback loop that makes the model smarter over time.")
    
    # Display retraining info if available
    if st.session_state.model and hasattr(st.session_state.model, 'get_model_info'):
        model_info = st.session_state.model.get_model_info()
        if model_info and model_info.get('retraining_cycles', 0) > 0:
            st.success(f"🚀 Model has completed {model_info['retraining_cycles']} retraining cycles")
            
            if 'validation_summary' in model_info:
                val_summary = model_info['validation_summary']
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Validations", val_summary['total_validations'])
                with col2:
                    st.metric("Avg Accuracy", f"{val_summary['average_accuracy']}%")
                with col3:
                    st.metric("Best Score", f"{val_summary['best_matches']}/6")
                with col4:
                    trend = val_summary['improvement_trend']
                    if trend == "Improving":
                        st.metric("Trend", trend, delta="⬆️")
                    elif trend == "Declining":
                        st.metric("Trend", trend, delta="⬇️")
                    else:
                        st.metric("Trend", trend)
    
    # Input for actual results
    st.subheader("📋 Enter Your Actual Results")
    with st.form("results_input_form"):
        actual_results = st.text_input(
            "Enter your 7 winning numbers:",
            placeholder="e.g., 7, 12, 23, 31, 42, 48, 52",
            help="Enter exactly 7 numbers between 1 and 52"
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
                st.subheader("🔍 Results Analysis & Learning")
                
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
                
                # Supervised Learning Controls
                st.subheader("🧠 Supervised Retraining Controls")
                
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.info("📚 **How it works**: Each prediction-outcome pair teaches the model. Good predictions reinforce successful patterns, while misses help the model learn what to avoid.")
                
                with col2:
                    # Add validation data to model
                    if st.button("📊 Add to Learning Dataset", type="primary"):
                        try:
                            # Add all predictions vs actual results to validation data
                            added_count = 0
                            for _, row in predictions_df.iterrows():
                                # Extract prediction numbers
                                prediction = extract_prediction_from_row(row)
                                if prediction:
                                    st.session_state.model.add_validation_data(
                                        prediction, 
                                        st.session_state.actual_results,
                                        {'upload_timestamp': pd.Timestamp.now()}
                                    )
                                    added_count += 1
                            
                            st.success(f"✅ Added {added_count} prediction-outcome pairs to learning dataset!")
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"❌ Error adding to learning dataset: {str(e)}")
                
                # Check if we can retrain
                if st.session_state.model and hasattr(st.session_state.model, 'validation_data'):
                    validation_count = len(st.session_state.model.validation_data)
                    
                    if validation_count >= 5:
                        st.subheader("🚀 Retrain Model with Learning Data")
                        
                        col1, col2 = st.columns([2, 1])
                        with col1:
                            st.write(f"📈 **Ready for retraining**: {validation_count} validation entries available")
                            st.write("🔄 **What happens**: The model will retrain using original data + validated predictions to improve accuracy")
                        
                        with col2:
                            if st.button("🎆 Retrain Model Now", type="secondary"):
                                try:
                                    with st.spinner("Retraining model with validated data..."):
                                        retrain_results = st.session_state.model.retrain_with_validation_data()
                                    
                                    st.success("✅ Model successfully retrained and enhanced!")
                                    
                                    # Display comprehensive retraining results
                                    if 'retraining_info' in retrain_results:
                                        info = retrain_results['retraining_info']
                                        st.subheader("🚀 Enhanced Model Performance")
                                        
                                        metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
                                        with metrics_col1:
                                            st.metric("Model Version", f"v{info.get('model_version', 1)}")
                                            st.metric("Retraining Cycle", info['cycle'])
                                        with metrics_col2:
                                            st.metric("Model Score", f"{retrain_results['test_score']:.4f}")
                                            score_improvement = info.get('model_score_improvement', 0)
                                            if score_improvement > 0:
                                                st.metric("Score Improvement", f"+{score_improvement:.4f}", delta=f"+{score_improvement:.4f}")
                                            else:
                                                st.metric("Score Change", f"{score_improvement:.4f}")
                                        with metrics_col3:
                                            st.metric("Learning Pairs", info['learning_pairs_created'])
                                            st.metric("Validation Used", info['validation_data_used'])
                                        with metrics_col4:
                                            st.metric("Total Training Size", info['total_training_size'])
                                            trend = info.get('performance_trend', 'Unknown')
                                            st.metric("Performance Trend", trend)
                                    
                                    st.info("🎯 **Next Step**: Go to Predictions page to generate new enhanced predictions with improved accuracy!")
                                    st.rerun()
                                    
                                except Exception as e:
                                    st.error(f"❌ Retraining failed: {str(e)}")
                    else:
                        st.info(f"🔄 Need {5 - validation_count} more validation entries before retraining is available")
                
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
                
                # Mobile-friendly download detailed results
                create_download_section(
                    data=results_table,
                    filename="results_analysis.csv",
                    file_type="csv",
                    label_prefix="Results Analysis CSV"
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
        
        # Format 1: New summary table format (Pos_1, Pos_2, ... Pos_7)
        if 'Pos_1' in row or any(col.startswith('Pos_') for col in predictions_df.columns):
            for i in range(1, 8):
                num_col = f'Pos_{i}'
                if num_col in row and pd.notna(row[num_col]):
                    try:
                        prediction_numbers.append(int(row[num_col]))
                        # Check for confidence in Avg_Confidence column
                        if 'Avg_Confidence' in row and pd.notna(row['Avg_Confidence']):
                            conf_str = str(row['Avg_Confidence']).replace('%', '')
                            try:
                                probabilities.append(float(conf_str))
                            except:
                                probabilities.append(0.0)
                        else:
                            probabilities.append(0.0)
                    except (ValueError, TypeError):
                        continue
        
        # Format 2: Alternative format with Num_1, Prob_1, Num_2, Prob_2, etc.
        elif 'Num_1' in row or any(col.startswith('Num_') for col in predictions_df.columns):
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
        
        # Format 1: New summary table format (Pos_1, Pos_2, ... Pos_7)
        if 'Pos_1' in row or any(col.startswith('Pos_') for col in predictions_df.columns):
            for i in range(1, 8):
                num_col = f'Pos_{i}'
                if num_col in row and pd.notna(row[num_col]):
                    try:
                        prediction_numbers.append(int(row[num_col]))
                        # Use confidence from Avg_Confidence column
                        if 'Avg_Confidence' in row and pd.notna(row['Avg_Confidence']):
                            prediction_probabilities.append(str(row['Avg_Confidence']))
                        else:
                            prediction_probabilities.append('N/A')
                    except (ValueError, TypeError):
                        continue
        
        # Format 2: Alternative format with Num_1, Prob_1, Num_2, Prob_2, etc.
        elif 'Num_1' in row or any(col.startswith('Num_') for col in predictions_df.columns):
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
            result_row[f'Num_{i+1}'] = str(num)
            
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
                result_row[f'Match_{i+1}'] = '-'
        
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
        
        # Mobile-friendly download training data
        create_download_section(
            data=full_df,
            filename="training_data.csv",
            file_type="csv",
            label_prefix="All Training Data"
        )
    else:
        st.info("ℹ️ No training data available yet.")

def extract_prediction_from_row(row):
    """
    Extract prediction numbers from a CSV row.
    Handles different CSV formats - extracts exactly 7 numbers.
    """
    prediction = []
    
    # Format 1: New summary table format (Pos_1, Pos_2, ... Pos_7)
    if 'Pos_1' in row:
        for i in range(1, 8):  # Pos_1 through Pos_7
            col_name = f'Pos_{i}'
            if col_name in row and pd.notna(row[col_name]):
                try:
                    prediction.append(int(row[col_name]))
                except (ValueError, TypeError):
                    pass
    
    # Format 2: Alternative format (Num_1, Num_2, ... Num_7)  
    elif any(f'Num_{i}' in row for i in range(1, 8)):
        for i in range(1, 8):  # Look for 7 numbers
            col_name = f'Num_{i}'
            if col_name in row and pd.notna(row[col_name]):
                try:
                    prediction.append(int(row[col_name]))
                except (ValueError, TypeError):
                    pass
    
    # Format 3: Simple numbered format (Num1, Num2, etc.)
    elif any(f'Num{i}' in row for i in range(1, 8)):
        for i in range(1, 8):  # Look for 7 numbers
            col_name = f'Num{i}'
            if col_name in row and pd.notna(row[col_name]):
                try:
                    prediction.append(int(row[col_name]))
                except (ValueError, TypeError):
                    pass
    
    # Format 4: Position-based format (Position 1, Position 2, etc.)
    elif any(f'Position {i}' in row for i in range(1, 8)):
        for i in range(1, 8):
            col_name = f'Position {i}'
            if col_name in row and pd.notna(row[col_name]):
                try:
                    prediction.append(int(row[col_name]))
                except (ValueError, TypeError):
                    pass
    
    # Format 5: Try column positions (0-based index) as last resort
    else:
        # Skip first column (usually ID) and extract next 7 numbers
        start_idx = 1 if len(row) > 7 else 0
        for i in range(start_idx, min(start_idx + 7, len(row))):
            if pd.notna(row.iloc[i]):
                try:
                    prediction.append(int(row.iloc[i]))
                except (ValueError, TypeError):
                    pass
    
    # Return exactly 7 numbers or None
    return prediction[:7] if len(prediction) >= 7 else None

def retraining_monitor_page():
    """
    Monitor retraining cycles, validation data, and model improvement over time.
    """
    st.header("📊 Retraining & Learning Monitor")
    
    if not st.session_state.model_trained:
        st.warning("⚠️ Please train a model first to see retraining information.")
        return
    
    model_info = st.session_state.model.get_model_info()
    
    if not model_info:
        st.error("❌ No model information available.")
        return
    
    # Overview metrics
    st.subheader("🚀 Model Evolution Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Retraining Cycles", model_info.get('retraining_cycles', 0))
    with col2:
        st.metric("Original Data Size", model_info.get('original_data_size', 0))
    with col3:
        st.metric("Validation Entries", model_info.get('validation_data_size', 0))
    with col4:
        st.metric("Training Sessions", len(model_info.get('training_history', [])))
    
    # Training history
    if model_info.get('training_history'):
        st.subheader("📋 Training History")
        
        history_df = pd.DataFrame(model_info['training_history'])
        
        # Create performance chart
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=history_df.index,
            y=history_df['test_score'],
            mode='lines+markers',
            name='Test Score',
            line=dict(color='blue')
        ))
        
        fig.add_trace(go.Scatter(
            x=history_df.index,
            y=history_df['mae'],
            mode='lines+markers',
            name='Mean Absolute Error',
            yaxis='y2',
            line=dict(color='red')
        ))
        
        fig.update_layout(
            title='Model Performance Over Training Cycles',
            xaxis_title='Training Cycle',
            yaxis=dict(title='Test Score', side='left'),
            yaxis2=dict(title='Mean Absolute Error', side='right', overlaying='y')
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Display training history table
        st.dataframe(history_df, use_container_width=True)
    
    # Validation summary
    if 'validation_summary' in model_info:
        val_summary = model_info['validation_summary']
        
        st.subheader("🎯 Validation Performance")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Total Validations", val_summary['total_validations'])
            st.metric("Average Accuracy", f"{val_summary['average_accuracy']}%")
            st.metric("Best Performance", f"{val_summary['best_matches']}/6 numbers")
        
        with col2:
            st.metric("Perfect Predictions", val_summary['perfect_predictions'])
            trend = val_summary['improvement_trend']
            trend_color = "normal"
            if trend == "Improving":
                trend_color = "inverse"
            elif trend == "Declining":
                trend_color = "off"
            st.metric("Performance Trend", trend, delta=None, delta_color=trend_color)
    
    # Validation data details
    if hasattr(st.session_state.model, 'validation_data') and st.session_state.model.validation_data:
        st.subheader("📊 Validation Data History")
        
        validation_data = st.session_state.model.validation_data
        
        # Create validation DataFrame
        val_records = []
        for i, entry in enumerate(validation_data):
            val_records.append({
                'Entry': i + 1,
                'Timestamp': entry['timestamp'].strftime('%Y-%m-%d %H:%M'),
                'Matches': entry['matches']['count'],
                'Accuracy': f"{entry['matches']['percentage']}%",
                'Matched Numbers': ', '.join(map(str, entry['matches']['matched_numbers']))
            })
        
        val_df = pd.DataFrame(val_records)
        st.dataframe(val_df, use_container_width=True)
        
        # Show accuracy trend chart
        if len(val_records) > 1:
            accuracy_values = [entry['matches']['percentage'] for entry in validation_data]
            
            fig_acc = go.Figure()
            fig_acc.add_trace(go.Scatter(
                x=list(range(1, len(accuracy_values) + 1)),
                y=accuracy_values,
                mode='lines+markers',
                name='Accuracy %',
                line=dict(color='green')
            ))
            
            fig_acc.update_layout(
                title='Prediction Accuracy Over Time',
                xaxis_title='Validation Entry',
                yaxis_title='Accuracy (%)',
                yaxis=dict(range=[0, 100])
            )
            
            st.plotly_chart(fig_acc, use_container_width=True)
    
    # Learning recommendations
    st.subheader("🧠 Learning Recommendations")
    
    if model_info.get('validation_data_size', 0) < 5:
        st.info("📚 **More data needed**: Add at least 5 prediction-outcome pairs to enable retraining.")
    elif model_info.get('retraining_cycles', 0) == 0:
        st.success("🚀 **Ready for first retraining**: You have enough validation data to improve the model!")
    else:
        val_summary = model_info.get('validation_summary', {})
        avg_accuracy = val_summary.get('average_accuracy', 0)
        
        if avg_accuracy < 30:
            st.warning("🔴 **Consider more training data**: Low accuracy suggests the model needs more diverse examples.")
        elif avg_accuracy < 50:
            st.info("🟡 **Moderate performance**: Continue adding validation data to improve accuracy.")
        else:
            st.success("🟢 **Good performance**: Model is learning well from the feedback loop!")

def supervised_learning_page():
    """
    Supervised Learning page for creating and managing training sets.
    """
    st.header("🎓 Supervised Learning Training Sets")
    
    if not st.session_state.model_trained:
        st.warning("Please train a model first to use supervised learning features.")
        return
    
    st.write("Create high-quality training sets to improve prediction accuracy through supervised learning.")
    
    # Current training sets overview
    model_info = st.session_state.model.get_model_info()
    supervised_count = model_info.get('supervised_sets_count', 0)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Training Sets", supervised_count)
    with col2:
        st.metric("Base Sequences", len(st.session_state.training_data))
    with col3:
        training_required = max(0, 10 - len(st.session_state.training_data))
        st.metric("Min. Sequences Needed", training_required)
    
    # Create supervised training sets
    if len(st.session_state.training_data) >= 10:
        st.subheader("🔧 Create Training Sets")
        
        col1, col2 = st.columns(2)
        with col1:
            target_sets = st.slider("Number of Sets to Create", 
                                   min_value=20, max_value=50, value=30,
                                   help="Creates 20-50 training sets as requested")
        with col2:
            if st.button("🚀 Generate Training Sets", type="primary"):
                with st.spinner("Creating supervised learning training sets..."):
                    try:
                        sets_created = st.session_state.model.create_supervised_training_sets(
                            st.session_state.training_data, target_sets)
                        st.success(f"Created {sets_created} supervised training sets!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error creating training sets: {str(e)}")
        
        # Display training sets information
        if hasattr(st.session_state.model, 'supervised_training_sets') and st.session_state.model.supervised_training_sets:
            st.subheader("📊 Training Sets Overview")
            
            sets_data = []
            for training_set in st.session_state.model.supervised_training_sets[:10]:  # Show top 10
                sets_data.append({
                    'Set ID': training_set['id'],
                    'Pattern Type': training_set['pattern_type'],
                    'Input Sequences': len(training_set['input_sequences']),
                    'Quality Score': f"{training_set['quality_score']:.3f}",
                    'Created': training_set['created_at'].strftime('%H:%M')
                })
            
            sets_df = pd.DataFrame(sets_data)
            st.dataframe(sets_df, use_container_width=True)
            
            # Quality distribution chart
            quality_scores = [s['quality_score'] for s in st.session_state.model.supervised_training_sets]
            
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=quality_scores,
                nbinsx=20,
                name='Quality Score Distribution',
                marker_color='lightblue'
            ))
            fig.update_layout(
                title='Training Set Quality Distribution',
                xaxis_title='Quality Score',
                yaxis_title='Count'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Pattern type distribution
            pattern_types = [s['pattern_type'] for s in st.session_state.model.supervised_training_sets]
            pattern_counts = pd.Series(pattern_types).value_counts()
            
            fig_pie = go.Figure()
            fig_pie.add_trace(go.Pie(
                labels=pattern_counts.index,
                values=pattern_counts.values,
                title="Training Set Pattern Types"
            ))
            st.plotly_chart(fig_pie, use_container_width=True)
            
    else:
        st.info(f"Need at least 10 training sequences to create supervised learning sets. Current: {len(st.session_state.training_data)}")
        st.write("Add more sequences in the Data Entry or Data Upload pages.")

def reinforcement_learning_page():
    """
    Reinforcement Learning page for managing RL episodes and rewards.
    """
    st.header("🧠 Reinforcement Learning Dashboard")
    
    if not st.session_state.model_trained:
        st.warning("Please train a model first to use reinforcement learning features.")
        return
    
    st.write("Track and analyze reinforcement learning episodes to improve prediction accuracy through reward-based learning.")
    
    # RL overview metrics
    model_info = st.session_state.model.get_model_info()
    rl_episodes = model_info.get('reinforcement_episodes', 0)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("RL Episodes", rl_episodes)
    with col2:
        if hasattr(st.session_state.model, 'reinforcement_episodes') and st.session_state.model.reinforcement_episodes:
            avg_reward = np.mean([ep['reward'] for ep in st.session_state.model.reinforcement_episodes])
            st.metric("Avg Reward", f"{avg_reward:.2f}")
        else:
            st.metric("Avg Reward", "0.00")
    with col3:
        if hasattr(st.session_state.model, 'reinforcement_episodes') and st.session_state.model.reinforcement_episodes:
            successful = len([ep for ep in st.session_state.model.reinforcement_episodes if ep['reward'] > 0])
            success_rate = (successful / len(st.session_state.model.reinforcement_episodes)) * 100
            st.metric("Success Rate", f"{success_rate:.1f}%")
        else:
            st.metric("Success Rate", "0.0%")
    with col4:
        pattern_count = 0
        if hasattr(st.session_state.model, 'accuracy_boosters'):
            pattern_count = len(st.session_state.model.accuracy_boosters.get('sequence_patterns', {}))
        st.metric("Patterns Learned", pattern_count)
    
    # Add RL episode manually
    st.subheader("➕ Add Reinforcement Learning Episode")
    
    with st.form("rl_episode_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            predicted_input = st.text_input(
                "Predicted Sequence (7 numbers)",
                placeholder="e.g., 7, 12, 23, 31, 42, 48, 52"
            )
        
        with col2:
            actual_input = st.text_input(
                "Actual Results (7 numbers)",
                placeholder="e.g., 5, 15, 25, 35, 45, 50, 2"
            )
        
        confidence = st.slider("Prediction Confidence", 0.0, 1.0, 0.5, 0.1)
        
        submitted = st.form_submit_button("Add RL Episode")
        
        if submitted:
            try:
                # Parse sequences
                predicted_seq = st.session_state.data_handler.parse_sequence_input(predicted_input)
                actual_seq = st.session_state.data_handler.parse_sequence_input(actual_input)
                
                # Add RL episode
                episode = st.session_state.model.add_reinforcement_episode(
                    predicted_seq, actual_seq, confidence
                )
                
                reward = episode['reward']
                match_count = episode['match_count']
                
                if reward > 0:
                    st.success(f"Episode added! Reward: {reward:.2f}, Matches: {match_count}/7")
                else:
                    st.info(f"Episode added. Reward: {reward:.2f}, Matches: {match_count}/7")
                
                st.rerun()
                
            except Exception as e:
                st.error(f"Error adding episode: {str(e)}")
    
    # RL Performance Analysis
    if hasattr(st.session_state.model, 'reinforcement_episodes') and st.session_state.model.reinforcement_episodes:
        st.subheader("📊 RL Performance Analysis")
        
        episodes = st.session_state.model.reinforcement_episodes
        
        # Reward over time
        rewards = [ep['reward'] for ep in episodes]
        match_counts = [ep['match_count'] for ep in episodes]
        
        fig = go.Figure()
        
        # Reward trend
        fig.add_trace(go.Scatter(
            x=list(range(1, len(rewards) + 1)),
            y=rewards,
            mode='lines+markers',
            name='Reward',
            line=dict(color='blue'),
            yaxis='y'
        ))
        
        # Match count trend
        fig.add_trace(go.Scatter(
            x=list(range(1, len(match_counts) + 1)),
            y=match_counts,
            mode='lines+markers',
            name='Match Count',
            line=dict(color='green'),
            yaxis='y2'
        ))
        
        fig.update_layout(
            title='Reinforcement Learning Progress',
            xaxis_title='Episode',
            yaxis=dict(title='Reward', side='left'),
            yaxis2=dict(title='Match Count', side='right', overlaying='y', range=[0, 7])
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Recent episodes table
        st.subheader("📝 Recent RL Episodes")
        recent_episodes = episodes[-10:]  # Last 10 episodes
        
        episode_data = []
        for i, ep in enumerate(recent_episodes):
            episode_data.append({
                'Episode': len(episodes) - len(recent_episodes) + i + 1,
                'Predicted': ', '.join(map(str, ep['predicted_sequence'])),
                'Actual': ', '.join(map(str, ep['actual_sequence'])),
                'Matches': ep['match_count'],
                'Reward': f"{ep['reward']:.2f}",
                'Confidence': f"{ep.get('confidence', 0):.2f}",
                'Time': ep['timestamp'].strftime('%H:%M')
            })
        
        episodes_df = pd.DataFrame(episode_data)
        st.dataframe(episodes_df, use_container_width=True)
        
        # Get RL summary
        try:
            rl_summary = st.session_state.model.get_reinforcement_summary()
            
            st.subheader("🎯 RL Summary Statistics")
            
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Match Distribution:**")
                if 'match_distribution' in rl_summary:
                    for matches, count in sorted(rl_summary['match_distribution'].items()):
                        st.write(f"- {matches} matches: {count} episodes")
                
                st.write(f"**Pattern Discoveries:** {rl_summary.get('pattern_discoveries', 0)}")
                st.write(f"**Position Insights:** {rl_summary.get('position_insights', 0)}")
            
            with col2:
                if 'best_episode' in rl_summary and rl_summary['best_episode']:
                    best_ep = rl_summary['best_episode']
                    st.write("**Best Episode:**")
                    st.write(f"- Reward: {best_ep['reward']:.2f}")
                    st.write(f"- Matches: {best_ep['match_count']}/7")
                    st.write(f"- Predicted: {', '.join(map(str, best_ep['predicted_sequence']))}")
        
        except Exception as e:
            st.error(f"Error getting RL summary: {str(e)}")
    
    else:
        st.info("No reinforcement learning episodes recorded yet. Add episodes above to start learning!")
    
    # Learning recommendations
    st.subheader("💡 RL Recommendations")
    
    if rl_episodes == 0:
        st.info("Start adding prediction-outcome pairs to enable reinforcement learning!")
    elif rl_episodes < 10:
        st.info("Add more episodes (target: 10+) to see meaningful learning patterns.")
    else:
        if hasattr(st.session_state.model, 'reinforcement_episodes'):
            recent_rewards = [ep['reward'] for ep in st.session_state.model.reinforcement_episodes[-5:]]
            avg_recent = np.mean(recent_rewards) if recent_rewards else 0
            
            if avg_recent > 3.0:
                st.success("Excellent progress! The model is learning effectively from rewards.")
            elif avg_recent > 1.0:
                st.info("Good learning progress. Continue adding episodes to improve further.")
            else:
                st.warning("Consider reviewing prediction strategies - recent rewards are low.")

def continuous_learning_page():
    st.header("🔄 Continuous Learning Dashboard")
    
    st.write("Monitor and manage the continuous learning system that improves predictions using database insights")
    
    # Database status
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💾 Database Status")
        if st.session_state.model.continuous_learning_enabled:
            st.success("✅ Database Connected")
            stats = st.session_state.model.get_database_stats()
            
            if 'error' not in stats:
                st.write("**Database Statistics:**")
                st.write(f"- Training sequences: {stats.get('training_sequences', 0)}")
                st.write(f"- Predictions: {stats.get('predictions', 0)}")
                st.write(f"- Validations: {stats.get('validations', 0)}")
                st.write(f"- Supervised sets: {stats.get('supervised_sets', 0)}")
                st.write(f"- Performance records: {stats.get('performance_records', 0)}")
                st.write(f"- Learned patterns: {stats.get('learned_patterns', 0)}")
            else:
                st.error(f"Database error: {stats['error']}")
        else:
            st.error("❌ Database Not Connected")
    
    with col2:
        st.subheader("📊 Learning Status")
        if st.session_state.model.continuous_learning_enabled:
            insights = st.session_state.model.db.get_learning_insights()
            
            if insights.get('status') == 'no_data':
                st.info("📈 No validation data yet - Add some predictions and validate them to start learning")
            elif insights.get('status') == 'error':
                st.error("❌ Error getting learning insights")
            else:
                st.write("**Learning Insights:**")
                st.write(f"- Total validations: {insights.get('total_validations', 0)}")
                st.write(f"- Average accuracy: {insights.get('avg_accuracy', 0):.1f}%")
                st.write(f"- Average reward: {insights.get('avg_reward', 0):.2f}")
                st.write(f"- Recent accuracy: {insights.get('recent_accuracy', 0):.1f}%")
                st.write(f"- Trend: {insights.get('improvement_trend', 'unknown')}")
                
                if insights.get('learning_ready'):
                    st.success("🎓 Ready for continuous learning!")
                else:
                    st.warning("⏳ Need more validation data")
        else:
            st.info("Database connection required for learning insights")
    
    st.markdown("---")
    
    # Continuous learning controls
    st.subheader("🤖 Continuous Learning Controls")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🔄 Sync with Database", help="Load latest data from database"):
            with st.spinner("Syncing with database..."):
                st.session_state.model.sync_with_database()
                st.success("✅ Database sync completed")
                st.rerun()
    
    with col2:
        if st.button("🎓 Auto-Create Supervised Sets", help="Create training sets from database data"):
            if st.session_state.model.continuous_learning_enabled:
                with st.spinner("Creating supervised training sets..."):
                    sets_created = st.session_state.model.auto_create_supervised_sets()
                    if sets_created > 0:
                        st.success(f"✅ Created {sets_created} supervised training sets")
                    else:
                        st.warning("⚠️ Need at least 10 training sequences to create sets")
                st.rerun()
            else:
                st.error("Database connection required")
    
    with col3:
        if st.button("🧠 Continuous Retrain", help="Retrain model with database insights"):
            if st.session_state.model.continuous_learning_enabled:
                with st.spinner("Performing continuous learning retraining..."):
                    results = st.session_state.model.continuous_learning_retrain()
                    
                    if results is None:
                        st.warning("⚠️ No learning insights available for retraining")
                    elif 'error' in results:
                        st.error(f"❌ Retraining error: {results['error']}")
                    elif 'message' in results:
                        st.warning(f"⚠️ {results['message']}")
                    else:
                        st.success("✅ Continuous learning retraining completed!")
                        
                        # Display results
                        if 'continuous_learning_info' in results:
                            info = results['continuous_learning_info']
                            st.write("**Retraining Results:**")
                            st.write(f"- Enhanced data size: {info.get('enhanced_data_size', 0)}")
                            st.write(f"- Original data size: {info.get('original_data_size', 0)}")
                            st.write(f"- Successful patterns used: {info.get('patterns_used', 0)}")
                            st.write(f"- Test score: {results.get('test_score', 0):.4f}")
                            st.write(f"- MAE: {results.get('mae', 0):.4f}")
                        
                        st.session_state.model_trained = True
                st.rerun()
            else:
                st.error("Database connection required")
    
    # Model performance history
    if st.session_state.model.continuous_learning_enabled:
        st.subheader("📈 Model Performance History")
        
        performance_history = st.session_state.model.db.get_model_performance_history(20)
        
        if performance_history:
            # Create performance dataframe
            df = pd.DataFrame(performance_history)
            
            # Display charts
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Test Score Over Time**")
                fig = px.line(df, x='created_at', y='test_score', 
                             title='Model Test Score Evolution')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.write("**Mean Absolute Error Over Time**")
                fig = px.line(df, x='created_at', y='mae', 
                             title='Model MAE Evolution')
                st.plotly_chart(fig, use_container_width=True)
            
            # Display recent performance table
            st.write("**Recent Performance Records**")
            display_df = df[['model_version', 'training_data_size', 'test_score', 'mae', 
                           'accuracy_improvement', 'retraining_cycles', 'created_at']].head(10)
            st.dataframe(display_df)
        else:
            st.info("📊 No performance history available yet")
    
    st.markdown("---")
    
    # Learned patterns visualization
    if st.session_state.model.continuous_learning_enabled:
        st.subheader("🔍 Learned Patterns")
        
        patterns = st.session_state.model.db.get_pattern_learning()
        
        if patterns:
            tabs = st.tabs(["Position Frequency", "Sequence Patterns", "Number Relationships"])
            
            with tabs[0]:
                st.write("**Numbers most frequently appearing at each position:**")
                position_patterns = {k: v for k, v in patterns.items() if 'position_frequency' in k}
                
                if position_patterns:
                    for pattern_key, pattern_info in position_patterns.items():
                        pos = pattern_key.split('_')[-1]
                        st.write(f"Position {pos}:")
                        pattern_data = pattern_info['pattern_data']
                        if pattern_data:
                            sorted_freq = sorted(pattern_data.items(), key=lambda x: x[1], reverse=True)[:10]
                            for num, freq in sorted_freq:
                                st.write(f"  - Number {num}: {freq} times")
                else:
                    st.info("No position frequency patterns learned yet")
            
            with tabs[1]:
                st.write("**Common sequence patterns discovered:**")
                seq_patterns = patterns.get('sequence_patterns')
                if seq_patterns:
                    pattern_data = seq_patterns['pattern_data']
                    if pattern_data:
                        st.write(f"Found {len(pattern_data)} sequence patterns")
                        # Show top patterns
                        sorted_patterns = sorted(pattern_data.items(), key=lambda x: x[1], reverse=True)[:10]
                        for pattern, weight in sorted_patterns:
                            st.write(f"  - Pattern: {pattern} (Weight: {weight:.2f})")
                    else:
                        st.info("No sequence patterns discovered yet")
                else:
                    st.info("No sequence patterns learned yet")
            
            with tabs[2]:
                st.write("**Number relationship patterns:**")
                rel_patterns = patterns.get('number_relationships')
                if rel_patterns:
                    pattern_data = rel_patterns['pattern_data']
                    if pattern_data:
                        st.write(f"Found {len(pattern_data)} number relationships")
                        # Show top relationships
                        sorted_rels = sorted(pattern_data.items(), key=lambda x: x[1], reverse=True)[:10]
                        for relationship, weight in sorted_rels:
                            st.write(f"  - Relationship: {relationship} (Weight: {weight:.2f})")
                    else:
                        st.info("No number relationships discovered yet")
                else:
                    st.info("No number relationships learned yet")
        else:
            st.info("🔍 No patterns learned yet - Train the model and add validation results to discover patterns")
    
    # Learning recommendations
    st.subheader("💡 Learning Recommendations")
    
    recommendations = []
    
    if not st.session_state.model.continuous_learning_enabled:
        recommendations.append("🔗 Enable database connection for continuous learning")
    else:
        stats = st.session_state.model.get_database_stats()
        
        if stats.get('training_sequences', 0) < 20:
            recommendations.append("📊 Add more training data (aim for at least 20 sequences)")
        
        if stats.get('validations', 0) < 5:
            recommendations.append("✅ Add more validation results by testing predictions")
        
        if stats.get('supervised_sets', 0) == 0:
            recommendations.append("🎓 Create supervised training sets from your data")
        
        if stats.get('performance_records', 0) == 0:
            recommendations.append("🧠 Perform continuous retraining to track improvements")
    
    if recommendations:
        for rec in recommendations:
            st.write(f"- {rec}")
    else:
        st.success("🎉 All systems operational! Your continuous learning setup is working well.")

if __name__ == "__main__":
    main()
