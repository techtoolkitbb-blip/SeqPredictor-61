import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class SequencePredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.model_type = None
        self.training_history = []
    
    def prepare_data(self, sequences):
        """
        Prepare sequence data for training.
        For sequence prediction, we'll use sliding window approach where
        we predict the next sequence based on patterns in the current sequence.
        """
        if len(sequences) < 2:
            raise ValueError("Need at least 2 sequences for training")
        
        # Convert to numpy array
        data = np.array(sequences)
        
        # For now, we'll use each sequence to predict variations of itself
        # This is a simplified approach - in practice, you might use temporal patterns
        X = []
        y = []
        
        # Create training pairs by using statistical variations
        for i, seq in enumerate(data):
            # Use current sequence as input
            X.append(seq)
            
            # Create target by using next sequence or synthetic variation
            if i < len(data) - 1:
                # Use next sequence as target
                y.append(data[i + 1])
            else:
                # For the last sequence, create a synthetic target
                # by applying small random variations within 1-51 range
                noise = np.random.normal(0, np.std(seq) * 0.1, 7)
                synthetic_target = seq + noise
                synthetic_target = np.clip(synthetic_target, 1, 51)
                y.append(synthetic_target)
        
        # Additional data augmentation: create variations
        for seq in data:
            # Add small perturbations to create more training examples
            for _ in range(2):  # Create 2 variations per sequence
                perturbation = np.random.normal(0, np.std(seq) * 0.05, 7)
                X.append(seq)
                varied_seq = seq + perturbation
                varied_seq = np.clip(varied_seq, 1, 51)  # Ensure within 1-51 range
                y.append(varied_seq)
        
        return np.array(X), np.array(y)
    
    def train(self, sequences, model_type="Neural Network", test_size=0.2, **kwargs):
        """
        Train the sequence prediction model.
        """
        try:
            # Prepare data
            X, y = self.prepare_data(sequences)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Scale the data
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Initialize model based on type
            if model_type == "Neural Network":
                base_model = MLPRegressor(
                    hidden_layer_sizes=kwargs.get('hidden_layer_sizes', (100,)),
                    max_iter=kwargs.get('max_iter', 500),
                    random_state=42,
                    early_stopping=True,
                    validation_fraction=0.1
                )
            elif model_type == "Random Forest":
                base_model = RandomForestRegressor(
                    n_estimators=kwargs.get('n_estimators', 100),
                    max_depth=kwargs.get('max_depth', 10),
                    random_state=42
                )
            elif model_type == "Support Vector Regression":
                base_model = SVR(
                    kernel=kwargs.get('kernel', 'rbf'),
                    C=kwargs.get('C', 1.0)
                )
            else:
                raise ValueError(f"Unsupported model type: {model_type}")
            
            # Wrap in MultiOutputRegressor for multi-target prediction
            self.model = MultiOutputRegressor(base_model)
            self.model_type = model_type
            
            # Train the model
            self.model.fit(X_train_scaled, y_train)
            
            # Make predictions for evaluation
            y_train_pred = self.model.predict(X_train_scaled)
            y_test_pred = self.model.predict(X_test_scaled)
            
            # Calculate metrics
            train_score = r2_score(y_train, y_train_pred)
            test_score = r2_score(y_test, y_test_pred)
            mae = mean_absolute_error(y_test, y_test_pred)
            
            self.is_trained = True
            
            # Save training statistics for better prediction generation
            self.save_training_stats(sequences)
            
            # Prepare results
            results = {
                'train_score': train_score,
                'test_score': test_score,
                'mae': mae,
                'n_samples': len(X),
                'n_features': X.shape[1]
            }
            
            # Add feature importance for applicable models
            if model_type == "Random Forest":
                # Get average feature importance across all estimators
                importances = []
                for estimator in self.model.estimators_:
                    importances.append(estimator.feature_importances_)
                results['feature_importance'] = np.mean(importances, axis=0)
            
            # Store training history
            self.training_history.append({
                'model_type': model_type,
                'test_score': test_score,
                'mae': mae,
                'n_samples': len(sequences)
            })
            
            return results
            
        except Exception as e:
            raise Exception(f"Training failed: {str(e)}")
    
    def predict(self, n_predictions=1):
        """
        Generate new sequence predictions with probability estimates.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        predictions = []
        
        # Use some statistics from training data to generate seed sequences
        if hasattr(self, 'training_stats'):
            mean_vals = self.training_stats['mean']
            std_vals = self.training_stats['std']
        else:
            # Default values if no training stats available (range 1-51)
            mean_vals = np.array([15, 20, 25, 30, 35, 40, 45])
            std_vals = np.array([8, 8, 8, 8, 8, 8, 8])
        
        for _ in range(n_predictions):
            # Generate multiple seed sequences to estimate variance
            n_samples = 100  # Number of samples for probability estimation
            all_predictions = []
            
            for _ in range(n_samples):
                # Generate a seed sequence based on learned patterns, constrained to 1-51
                seed_sequence = np.random.normal(mean_vals, std_vals)
                seed_sequence = np.clip(seed_sequence, 1, 51)
                
                # Scale the seed sequence
                seed_scaled = self.scaler.transform(seed_sequence.reshape(1, -1))
                
                # Generate prediction
                raw_prediction = self.model.predict(seed_scaled)[0]
                
                # Round to integers and ensure values are between 1 and 51
                prediction = np.round(raw_prediction)
                prediction = np.clip(prediction, 1, 51).astype(int)
                
                all_predictions.append(prediction)
            
            # Calculate statistics from all predictions
            all_predictions = np.array(all_predictions)
            
            # Get probability distribution for each position
            position_distributions = []
            for pos in range(7):
                position_predictions = all_predictions[:, pos]
                unique_vals, counts = np.unique(position_predictions, return_counts=True)
                probabilities_for_pos = counts / n_samples
                
                # Store as list of (value, probability) tuples, sorted by probability
                pos_dist = list(zip(unique_vals, probabilities_for_pos))
                pos_dist.sort(key=lambda x: x[1], reverse=True)  # Sort by probability descending
                position_distributions.append(pos_dist)
            
            # Select final prediction ensuring no duplicates
            final_prediction = []
            probabilities = []
            used_numbers = set()
            
            # First pass: select the most probable number for each position if not already used
            for pos in range(7):
                best_choice = None
                best_prob = 0
                
                for value, prob in position_distributions[pos]:
                    if int(value) not in used_numbers:
                        best_choice = int(value)
                        best_prob = prob
                        break
                
                if best_choice is not None:
                    final_prediction.append(best_choice)
                    probabilities.append(round(best_prob * 100, 1))
                    used_numbers.add(best_choice)
                else:
                    # Fallback: find any unused number (should rarely happen)
                    for num in range(1, 52):
                        if num not in used_numbers:
                            final_prediction.append(num)
                            probabilities.append(10.0)  # Low default probability
                            used_numbers.add(num)
                            break
            
            # Second pass: improve selections if we can find better alternatives
            # This handles cases where duplicate removal created suboptimal choices
            improved = True
            iterations = 0
            while improved and iterations < 5:  # Limit iterations to prevent infinite loops
                improved = False
                iterations += 1
                
                for pos in range(7):
                    current_num = final_prediction[pos]
                    current_prob = probabilities[pos] / 100
                    
                    # Look for better alternatives for this position
                    for value, prob in position_distributions[pos]:
                        candidate_num = int(value)
                        
                        # Skip if this number is already used elsewhere or is current number
                        if candidate_num in used_numbers and candidate_num != current_num:
                            continue
                        
                        # If we find a significantly better option, consider swapping
                        if prob > current_prob + 0.1:  # 10% threshold for improvement
                            # Remove current number from used set temporarily
                            used_numbers.remove(current_num)
                            
                            # Update to better choice
                            final_prediction[pos] = candidate_num
                            probabilities[pos] = round(prob * 100, 1)
                            used_numbers.add(candidate_num)
                            improved = True
                            break
            
            # Final validation to ensure no duplicates
            final_prediction, probabilities = self._ensure_no_duplicates(final_prediction, probabilities)
            
            predictions.append({
                'numbers': final_prediction,
                'probabilities': probabilities,
                'overall_confidence': round(np.mean(probabilities), 1),
                'unique_numbers': len(set(final_prediction)) == 7  # Verification flag
            })
        
        return predictions
    
    def _ensure_no_duplicates(self, prediction, probabilities):
        """
        Final validation to ensure no duplicate numbers in the prediction.
        If duplicates exist, replace lower probability duplicates with unused numbers.
        """
        prediction = list(prediction)
        probabilities = list(probabilities)
        used_numbers = set()
        
        for i in range(len(prediction)):
            if prediction[i] in used_numbers:
                # Found duplicate, need to replace it
                original_prob = probabilities[i]
                
                # Find an unused number between 1-51
                replacement = None
                for num in range(1, 52):
                    if num not in used_numbers and num not in prediction:
                        replacement = num
                        break
                
                if replacement is not None:
                    prediction[i] = replacement
                    # Reduce probability slightly since this is a replacement
                    probabilities[i] = max(5.0, original_prob * 0.8)
                else:
                    # Emergency fallback (should never happen with 1-51 range and 7 numbers)
                    prediction[i] = 1
                    probabilities[i] = 5.0
            
            used_numbers.add(prediction[i])
        
        return prediction, probabilities
    
    def save_training_stats(self, sequences):
        """
        Save statistics from training data for prediction generation.
        """
        data = np.array(sequences)
        self.training_stats = {
            'mean': np.mean(data, axis=0),
            'std': np.std(data, axis=0),
            'min': np.min(data, axis=0),
            'max': np.max(data, axis=0)
        }
    
    def get_model_info(self):
        """
        Get information about the trained model.
        """
        if not self.is_trained:
            return None
        
        return {
            'model_type': self.model_type,
            'is_trained': self.is_trained,
            'training_history': self.training_history
        }
