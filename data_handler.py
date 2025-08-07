import pandas as pd
import numpy as np
import re
from typing import List, Optional

class DataHandler:
    def __init__(self):
        self.valid_sequence_length = 7  # Input training data still uses 7 numbers
    
    def parse_sequence_input(self, input_string: str) -> Optional[List[float]]:
        """
        Parse a string input into a 7-number sequence.
        Accepts comma-separated, space-separated, or mixed formats.
        """
        if not input_string or not input_string.strip():
            raise ValueError("Input string is empty")
        
        # Clean the input string
        cleaned = input_string.strip()
        
        # Split by comma, semicolon, or whitespace
        # Use regex to split by multiple delimiters
        numbers = re.split(r'[,;\s]+', cleaned)
        
        # Filter out empty strings
        numbers = [n.strip() for n in numbers if n.strip()]
        
        if len(numbers) != self.valid_sequence_length:
            raise ValueError(f"Expected exactly {self.valid_sequence_length} numbers, got {len(numbers)}")
        
        try:
            # Convert to floats
            parsed_numbers = [float(n) for n in numbers]
            
            # Basic validation
            if any(np.isnan(n) or np.isinf(n) for n in parsed_numbers):
                raise ValueError("Invalid numbers detected (NaN or infinity)")
            
            return parsed_numbers
            
        except ValueError as e:
            if "could not convert" in str(e):
                raise ValueError("All values must be valid numbers")
            else:
                raise e
    
    def process_csv_data(self, df: pd.DataFrame) -> List[List[float]]:
        """
        Process CSV data and extract valid 7-number sequences.
        """
        if df is None or df.empty:
            raise ValueError("CSV data is empty")
        
        processed_sequences = []
        
        # Case 1: CSV has exactly 7 columns
        if len(df.columns) == self.valid_sequence_length:
            for idx, row in df.iterrows():
                try:
                    # Convert row to list of numbers
                    sequence = [float(val) for val in row.values]
                    
                    # Validate the sequence
                    if len(sequence) == self.valid_sequence_length:
                        if not any(np.isnan(n) or np.isinf(n) for n in sequence):
                            processed_sequences.append(sequence)
                        else:
                            print(f"Skipping row {idx + 1}: contains invalid values")
                    else:
                        print(f"Skipping row {idx + 1}: incorrect length")
                        
                except (ValueError, TypeError) as e:
                    print(f"Skipping row {idx + 1}: {str(e)}")
                    continue
        
        # Case 2: CSV has 1 column with comma-separated values
        elif len(df.columns) == 1:
            column_name = df.columns[0]
            for idx, row in df.iterrows():
                try:
                    # Try to parse the single cell as a sequence
                    cell_value = str(row[column_name])
                    sequence = self.parse_sequence_input(cell_value)
                    
                    if sequence:
                        processed_sequences.append(sequence)
                        
                except Exception as e:
                    print(f"Skipping row {idx + 1}: {str(e)}")
                    continue
        
        # Case 3: CSV has more than 7 columns - use first 7
        elif len(df.columns) > self.valid_sequence_length:
            first_7_cols = df.columns[:self.valid_sequence_length]
            for idx, row in df.iterrows():
                try:
                    # Use only first 7 columns
                    sequence = [float(row[col]) for col in first_7_cols]
                    
                    if not any(np.isnan(n) or np.isinf(n) for n in sequence):
                        processed_sequences.append(sequence)
                    else:
                        print(f"Skipping row {idx + 1}: contains invalid values")
                        
                except (ValueError, TypeError) as e:
                    print(f"Skipping row {idx + 1}: {str(e)}")
                    continue
        
        else:
            raise ValueError(f"CSV must have 1, 7, or more columns, got {len(df.columns)}")
        
        if not processed_sequences:
            raise ValueError("No valid sequences found in the CSV data")
        
        return processed_sequences
    
    def validate_sequence(self, sequence: List[float]) -> bool:
        """
        Validate a single sequence.
        """
        if not isinstance(sequence, (list, tuple, np.ndarray)):
            return False
        
        if len(sequence) != self.valid_sequence_length:
            return False
        
        try:
            # Check if all values are valid numbers
            for val in sequence:
                if not isinstance(val, (int, float, np.number)):
                    return False
                if np.isnan(val) or np.isinf(val):
                    return False
            return True
        except:
            return False
    
    def get_sequence_statistics(self, sequences: List[List[float]]) -> dict:
        """
        Calculate statistics for a list of sequences.
        """
        if not sequences:
            return {}
        
        # Convert to numpy array for easy calculation
        data = np.array(sequences)
        
        stats = {
            'count': len(sequences),
            'mean': np.mean(data, axis=0).tolist(),
            'std': np.std(data, axis=0).tolist(),
            'min': np.min(data, axis=0).tolist(),
            'max': np.max(data, axis=0).tolist(),
            'overall_mean': np.mean(data),
            'overall_std': np.std(data),
            'overall_min': np.min(data),
            'overall_max': np.max(data)
        }
        
        return stats
    
    def export_sequences_to_csv(self, sequences: List[List[float]], filename: str = "sequences.csv") -> str:
        """
        Export sequences to CSV format.
        """
        if not sequences:
            raise ValueError("No sequences to export")
        
        # Create DataFrame
        df = pd.DataFrame(sequences)
        df.columns = [f'Number_{i+1}' for i in range(self.valid_sequence_length)]
        
        # Convert to CSV string
        csv_string = df.to_csv(index=False)
        return csv_string
    
    def clean_and_validate_data(self, sequences: List[List[float]]) -> List[List[float]]:
        """
        Clean and validate a list of sequences, removing invalid ones.
        """
        valid_sequences = []
        
        for i, sequence in enumerate(sequences):
            if self.validate_sequence(sequence):
                valid_sequences.append(sequence)
            else:
                print(f"Removed invalid sequence at index {i}: {sequence}")
        
        return valid_sequences
