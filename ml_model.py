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
                synthetic_target = np.clip(synthetic_target, 1, 52)
                y.append(synthetic_target)
        
        # Additional data augmentation: create variations
        for seq in data:
            # Add small perturbations to create more training examples
            for _ in range(2):  # Create 2 variations per sequence
                perturbation = np.random.normal(0, np.std(seq) * 0.05, 7)
                X.append(seq)
                varied_seq = seq + perturbation
                varied_seq = np.clip(varied_seq, 1, 52)  # Ensure within 1-52 range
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
            # Default values if no training stats available (range 1-52)
            mean_vals = np.array([15, 20, 25, 30, 35, 40, 45])
            std_vals = np.array([8, 8, 8, 8, 8, 8, 8])
        
        for _ in range(n_predictions):
            # Generate multiple seed sequences to estimate variance
            n_samples = 100  # Number of samples for probability estimation
            all_predictions = []
            
            for _ in range(n_samples):
                # Generate a seed sequence based on learned patterns, constrained to 1-52
                seed_sequence = np.random.normal(mean_vals, std_vals)
                seed_sequence = np.clip(seed_sequence, 1, 52)
                
                # Scale the seed sequence
                seed_scaled = self.scaler.transform(seed_sequence.reshape(1, -1))
                
                # Generate prediction
                raw_prediction = self.model.predict(seed_scaled)[0]
                
                # Round to integers and ensure values are between 1 and 52
                prediction = np.round(raw_prediction)
                prediction = np.clip(prediction, 1, 52).astype(int)
                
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
            
            # NEW LOGIC: Generate 7 numbers with minimum 25% probability, then select top 6
            
            # Step 1: Find candidates for each position with minimum 25% probability
            position_candidates = []
            for pos in range(7):
                candidates = []
                for value, prob in position_distributions[pos]:
                    if prob >= 0.25:  # Minimum 25% probability requirement
                        candidates.append((int(value), prob))
                
                # If no candidates meet 25% threshold, take the top candidates anyway
                if not candidates:
                    # Take top 3 candidates regardless of probability
                    top_candidates = position_distributions[pos][:3]
                    candidates = [(int(value), prob) for value, prob in top_candidates]
                
                position_candidates.append(candidates)
            
            # Step 2: Generate all possible 7-number combinations ensuring no duplicates
            # Use a greedy approach to find the best combination
            best_combination = None
            best_total_prob = 0
            
            # Try multiple attempts to find good combinations
            for attempt in range(50):  # Try 50 different combinations
                temp_prediction = []
                temp_probabilities = []
                used_numbers = set()
                
                # Shuffle position order to try different selection patterns
                positions = list(range(7))
                np.random.shuffle(positions)
                
                success = True
                for pos in positions:
                    # Find best available candidate for this position
                    best_choice = None
                    best_prob = 0
                    
                    for value, prob in position_candidates[pos]:
                        if value not in used_numbers and prob >= 0.25:
                            best_choice = value
                            best_prob = prob
                            break
                    
                    # If no 25%+ candidate available, try any unused number from candidates
                    if best_choice is None:
                        for value, prob in position_candidates[pos]:
                            if value not in used_numbers:
                                best_choice = value
                                best_prob = prob
                                break
                    
                    # Last resort: find any unused number from 1-52
                    if best_choice is None:
                        for num in range(1, 53):
                            if num not in used_numbers:
                                best_choice = num
                                best_prob = 0.1  # Very low probability
                                break
                    
                    if best_choice is None:
                        success = False
                        break
                    
                    temp_prediction.append(best_choice)
                    temp_probabilities.append(best_prob)
                    used_numbers.add(best_choice)
                
                if success and len(temp_prediction) == 7:
                    total_prob = sum(temp_probabilities)
                    if total_prob > best_total_prob:
                        best_total_prob = total_prob
                        best_combination = (temp_prediction.copy(), temp_probabilities.copy())
            
            # Step 3: Select the 6 highest probability numbers from the 7
            if best_combination is None:
                # Fallback: generate a basic combination
                final_prediction = []
                probabilities = []
                for pos in range(7):
                    if position_candidates[pos]:
                        value, prob = position_candidates[pos][0]
                        final_prediction.append(value)
                        probabilities.append(prob)
                    else:
                        final_prediction.append(pos + 1)
                        probabilities.append(0.1)
            else:
                final_prediction, probabilities = best_combination
            
            # Convert probabilities to percentages
            probabilities = [round(prob * 100, 1) for prob in probabilities]
            
            # Step 4: Select top 6 numbers by probability
            number_prob_pairs = list(zip(final_prediction, probabilities))
            number_prob_pairs.sort(key=lambda x: x[1], reverse=True)  # Sort by probability
            
            # Take top 6
            top_6_pairs = number_prob_pairs[:6]
            final_6_numbers = [pair[0] for pair in top_6_pairs]
            final_6_probabilities = [pair[1] for pair in top_6_pairs]
            
            # Ensure final validation for duplicates
            final_6_numbers, final_6_probabilities = self._ensure_no_duplicates(final_6_numbers, final_6_probabilities)
            
            predictions.append({
                'numbers': final_6_numbers,
                'probabilities': final_6_probabilities,
                'overall_confidence': round(np.mean(final_6_probabilities), 1),
                'unique_numbers': len(set(final_6_numbers)) == 6,  # Verification flag
                'all_7_numbers': final_prediction,  # Keep the original 7 for reference
                'all_7_probabilities': probabilities  # Keep original 7 probabilities
            })
        
        return predictions
    
    def get_prediction_summary(self, predictions_list):
        """
        Analyze predictions to find most occurring numbers and highest probability numbers.
        """
        if not predictions_list:
            return {}
        
        # Collect all numbers and their probabilities
        all_numbers = []
        number_probabilities = {}
        
        for pred in predictions_list:
            if isinstance(pred, dict) and 'numbers' in pred:
                numbers = pred['numbers']
                probabilities = pred['probabilities']
                
                for num, prob in zip(numbers, probabilities):
                    all_numbers.append(num)
                    if num not in number_probabilities:
                        number_probabilities[num] = []
                    number_probabilities[num].append(prob)
        
        # Count occurrences
        from collections import Counter
        number_counts = Counter(all_numbers)
        
        # Calculate average probabilities for each number
        avg_probabilities = {}
        for num, probs in number_probabilities.items():
            avg_probabilities[num] = round(sum(probs) / len(probs), 1)
        
        # Get top 10 most occurring numbers
        most_occurring = number_counts.most_common(10)
        
        # Get top 10 highest average probability numbers
        sorted_by_prob = sorted(avg_probabilities.items(), key=lambda x: x[1], reverse=True)
        highest_probability = sorted_by_prob[:10]
        
        return {
            'most_occurring': most_occurring,
            'highest_probability': highest_probability,
            'total_predictions': len(predictions_list),
            'unique_numbers_used': len(set(all_numbers))
        }
    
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
                
                # Find an unused number between 1-52
                replacement = None
                for num in range(1, 53):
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
