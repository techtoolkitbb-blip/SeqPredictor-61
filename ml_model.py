import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from database_manager import DatabaseManager
import warnings
warnings.filterwarnings('ignore')

class SequencePredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.model_type = None
        self.training_history = []
        self.validation_data = []  # Store validated predictions for retraining
        self.retraining_cycles = 0
        self.original_training_data = []  # Keep track of original data
        self.model_version = 1  # Track model improvements
        self.performance_history = []  # Track performance improvements over time
        self.learning_rate_schedule = []  # Track learning rate adjustments
        self.best_validation_score = None
        self.retrain_improvement_threshold = 0.05  # Minimum improvement to consider retraining successful
        
        # Enhanced Supervised Learning Components
        self.supervised_training_sets = []  # Store curated training sets for supervised learning
        self.reinforcement_episodes = []  # Store RL episodes with rewards
        self.pattern_memory = {}  # Store discovered patterns for improved accuracy
        self.confidence_threshold = 0.7  # Minimum confidence for high-quality predictions
        self.reward_system = {
            'exact_match': 10.0,  # All 7 numbers match
            'partial_match_6': 8.0,  # 6 numbers match
            'partial_match_5': 5.0,  # 5 numbers match
            'partial_match_4': 3.0,  # 4 numbers match
            'partial_match_3': 1.0,  # 3 numbers match
            'low_match': -0.5  # Less than 3 matches
        }
        self.accuracy_boosters = {
            'position_frequency': {},  # Track frequency of numbers at specific positions
            'sequence_patterns': {},  # Common sequence patterns
            'number_relationships': {},  # Relationships between numbers
            'temporal_patterns': []  # Time-based patterns if available
        }
        
        # Database integration for continuous learning
        try:
            self.db = DatabaseManager()
            self.continuous_learning_enabled = True
        except Exception as e:
            print(f"Database connection failed: {e}")
            self.db = None
            self.continuous_learning_enabled = False
    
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
                # by applying small random variations within 1-52 range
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
    
    def _analyze_sequences(self, sequences):
        """
        Analyze sequence patterns and statistics.
        """
        if not sequences:
            return {}
        
        data = np.array(sequences)
        
        # Basic statistics
        analysis = {
            'total_sequences': len(sequences),
            'number_range': {
                'min': int(np.min(data)),
                'max': int(np.max(data)),
                'mean': float(np.mean(data)),
                'std': float(np.std(data))
            },
            'position_stats': {},
            'patterns': {},
            'unique_numbers': len(np.unique(data))
        }
        
        # Position-wise analysis
        for pos in range(7):
            pos_data = data[:, pos]
            analysis['position_stats'][f'position_{pos+1}'] = {
                'mean': float(np.mean(pos_data)),
                'std': float(np.std(pos_data)),
                'min': int(np.min(pos_data)),
                'max': int(np.max(pos_data)),
                'most_common': int(np.bincount(pos_data.astype(int)).argmax())
            }
        
        # Pattern analysis
        analysis['patterns']['consecutive_pairs'] = self._count_consecutive_pairs(data)
        analysis['patterns']['even_odd_distribution'] = self._analyze_even_odd(data)
        analysis['patterns']['number_gaps'] = self._analyze_gaps(data)
        
        return analysis
    
    def _count_consecutive_pairs(self, data):
        """Count consecutive number pairs in sequences."""
        consecutive_count = 0
        total_pairs = 0
        
        for seq in data:
            for i in range(len(seq) - 1):
                if abs(seq[i] - seq[i+1]) == 1:
                    consecutive_count += 1
                total_pairs += 1
        
        return {
            'count': consecutive_count,
            'percentage': (consecutive_count / total_pairs * 100) if total_pairs > 0 else 0
        }
    
    def _analyze_even_odd(self, data):
        """Analyze even/odd number distribution."""
        even_count = np.sum(data % 2 == 0)
        odd_count = np.sum(data % 2 == 1)
        total = even_count + odd_count
        
        return {
            'even_count': int(even_count),
            'odd_count': int(odd_count),
            'even_percentage': (even_count / total * 100) if total > 0 else 0,
            'odd_percentage': (odd_count / total * 100) if total > 0 else 0
        }
    
    def _analyze_gaps(self, data):
        """Analyze gaps between consecutive numbers in each sequence."""
        gaps = []
        for seq in data:
            sorted_seq = np.sort(seq)
            seq_gaps = np.diff(sorted_seq)
            gaps.extend(seq_gaps)
        
        if gaps:
            return {
                'average_gap': float(np.mean(gaps)),
                'max_gap': int(np.max(gaps)),
                'min_gap': int(np.min(gaps))
            }
        return {'average_gap': 0, 'max_gap': 0, 'min_gap': 0}
    
    def train(self, sequences, model_type="Neural Network", test_size=0.2, progress_callback=None, **kwargs):
        """
        Train the sequence prediction model with detailed tracking.
        """
        import time
        start_time = time.time()
        
        try:
            if progress_callback:
                progress_callback("Analyzing input sequences...", 10)
                
            # Analyze sequences for patterns
            sequence_analysis = self._analyze_sequences(sequences)
            
            if progress_callback:
                progress_callback("Preparing training data...", 20)
                
            # Prepare data
            X, y = self.prepare_data(sequences)
            
            if progress_callback:
                progress_callback("Splitting and scaling data...", 30)
                
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Scale the data
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            if progress_callback:
                progress_callback(f"Initializing {model_type} model...", 40)
            
            # Initialize model based on type
            if model_type == "Neural Network":
                # Get user-specified parameters with much higher limits for advanced training
                hidden_layer_sizes = kwargs.get('hidden_layer_sizes', (300, 200, 100))
                max_iter = kwargs.get('max_iter', 2000)
                learning_rate_init = kwargs.get('learning_rate_init', 0.001)
                alpha = kwargs.get('alpha', 0.0001)
                solver = kwargs.get('solver', 'adam')
                activation = kwargs.get('activation', 'relu')
                n_iter_no_change = kwargs.get('n_iter_no_change', 20)
                
                # Enhanced parameter validation for reinforcement learning
                if self.retraining_cycles > 0:
                    # Adjust learning rate for retraining (adaptive learning)
                    learning_rate_init = max(learning_rate_init * 0.8, 0.00001)  # Reduce LR for fine-tuning
                    n_iter_no_change = min(n_iter_no_change + 5, 50)  # Allow more patience for retraining
                    if progress_callback:
                        progress_callback(f"Retraining cycle {self.retraining_cycles}: Adaptive LR={learning_rate_init:.6f}", 42)
                
                # Debug: Log the actual parameters being used
                if progress_callback:
                    progress_callback(f"Using architecture: {hidden_layer_sizes}, max_iter: {max_iter}, lr: {learning_rate_init}", 43)
                
                base_model = MLPRegressor(
                    hidden_layer_sizes=hidden_layer_sizes,
                    max_iter=max_iter,
                    learning_rate_init=learning_rate_init,
                    alpha=alpha,
                    beta_1=kwargs.get('beta_1', 0.9),  # Adam optimizer parameter
                    beta_2=kwargs.get('beta_2', 0.999),  # Adam optimizer parameter
                    solver=solver,
                    activation=activation,
                    random_state=42,
                    early_stopping=True,
                    validation_fraction=0.15,  # Increased validation fraction
                    n_iter_no_change=n_iter_no_change,
                    tol=kwargs.get('tol', 1e-4),  # Tolerance for optimization
                    warm_start=True if self.retraining_cycles > 0 else False  # Enable warm start for retraining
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
            
            if progress_callback:
                progress_callback("Training model (this may take a while)...", 50)
            
            # Train the model
            self.model.fit(X_train_scaled, y_train)
            
            if progress_callback:
                progress_callback("Evaluating model performance...", 80)
            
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
            
            # Calculate training time
            training_time = time.time() - start_time
            
            if progress_callback:
                progress_callback("Finalizing results...", 95)
            
            # Prepare comprehensive results
            results = {
                'train_score': train_score,
                'test_score': test_score,
                'mae': mae,
                'n_samples': len(X),
                'n_features': X.shape[1],
                'training_time': training_time,
                'sequence_analysis': sequence_analysis,
                'data_split': {
                    'total_samples': len(X),
                    'training_samples': len(X_train),
                    'test_samples': len(X_test),
                    'test_percentage': test_size * 100
                },
                'model_config': {
                    'model_type': model_type,
                    'parameters_received': kwargs,
                    'actual_model_params': self._get_model_params() if model_type == "Neural Network" else {}
                }
            }
            
            # Add feature importance for applicable models
            if model_type == "Random Forest" and hasattr(self.model, 'estimators_'):
                # Get average feature importance across all estimators
                importances = []
                for estimator in self.model.estimators_:
                    if hasattr(estimator, 'feature_importances_'):
                        importances.append(estimator.feature_importances_)
                if importances:
                    results['feature_importance'] = np.mean(importances, axis=0)
            
            # Store original training data if this is the first training
            if self.retraining_cycles == 0:
                self.original_training_data = sequences.copy()
            
            # Store training history
            self.training_history.append({
                'model_type': model_type,
                'test_score': test_score,
                'mae': mae,
                'n_samples': len(sequences),
                'retraining_cycle': self.retraining_cycles
            })
            
            return results
            
        except Exception as e:
            raise Exception(f"Training failed: {str(e)}")
    
    def _get_model_params(self):
        """Get the actual parameters used by the trained model."""
        if self.model and hasattr(self.model, 'estimators_'):
            # For MultiOutputRegressor, get params from first estimator
            first_estimator = self.model.estimators_[0]
            if hasattr(first_estimator, 'get_params'):
                return first_estimator.get_params()
        return {}
    
    def predict(self, n_predictions=1):
        """
        Generate new sequence predictions with enhanced probability estimates and reinforcement learning.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        predictions = []
        
        # Enhanced prediction using supervised learning and reinforcement learning insights
        enhanced_seed_generation = False
        mean_vals = None
        std_vals = None
        
        # Primary: Use reinforcement learning patterns if available
        if self.reinforcement_episodes:
            successful_rl_episodes = [ep for ep in self.reinforcement_episodes if ep['reward'] > 1.0]
            if successful_rl_episodes:
                successful_sequences = [ep['predicted_sequence'] for ep in successful_rl_episodes]
                rl_means = np.mean(successful_sequences, axis=0)
                rl_stds = np.std(successful_sequences, axis=0)
                
                # Weight recent episodes more heavily
                recent_episodes = successful_rl_episodes[-20:]  # Last 20 successful episodes
                if len(recent_episodes) >= 5:
                    recent_sequences = [ep['predicted_sequence'] for ep in recent_episodes]
                    recent_means = np.mean(recent_sequences, axis=0)
                    recent_stds = np.std(recent_sequences, axis=0)
                    
                    # Blend recent and all successful RL data
                    mean_vals = 0.7 * recent_means + 0.3 * rl_means
                    std_vals = 0.7 * recent_stds + 0.3 * rl_stds
                    enhanced_seed_generation = True
        
        # Secondary: Use supervised learning training sets if available
        if not enhanced_seed_generation and self.supervised_training_sets:
            # Use high-quality supervised training sets
            high_quality_sets = [s for s in self.supervised_training_sets if s['quality_score'] > 0.6]
            if high_quality_sets:
                all_targets = []
                for training_set in high_quality_sets[:10]:  # Use top 10 sets
                    all_targets.extend(training_set['target_sequences'])
                
                if all_targets:
                    supervised_means = np.mean(all_targets, axis=0)
                    supervised_stds = np.std(all_targets, axis=0)
                    mean_vals = supervised_means
                    std_vals = supervised_stds
                    enhanced_seed_generation = True
        
        # Tertiary: Use validation data patterns if available
        if not enhanced_seed_generation and self.validation_data:
            successful_patterns = []
            for entry in self.validation_data:
                if entry['matches']['percentage'] > 30:  # Use predictions with >30% success rate
                    successful_patterns.append(entry['predicted'])
            
            if successful_patterns:
                enhanced_seed_generation = True
                # Incorporate successful patterns into seed generation
                pattern_influence = 0.3  # 30% influence from successful patterns
                successful_means = np.mean(successful_patterns, axis=0)
                successful_stds = np.std(successful_patterns, axis=0)
                # Blend with original stats
                if hasattr(self, 'training_stats'):
                    mean_vals = (1 - pattern_influence) * self.training_stats['mean'] + pattern_influence * successful_means
                    std_vals = (1 - pattern_influence) * self.training_stats['std'] + pattern_influence * successful_stds
                else:
                    mean_vals = successful_means
                    std_vals = successful_stds
        
        # Fallback: Use training statistics or defaults
        if not enhanced_seed_generation:
            if hasattr(self, 'training_stats'):
                mean_vals = self.training_stats['mean']
                std_vals = self.training_stats['std']
            else:
                # Default values if no training stats available (range 1-52)
                mean_vals = np.array([15, 20, 25, 30, 35, 40, 50])
                std_vals = np.array([10, 10, 10, 10, 10, 10, 10])
        
        # Enhance prediction using pattern memory from accuracy boosters
        if hasattr(self, 'accuracy_boosters') and self.accuracy_boosters['position_frequency']:
            # Bias seed generation toward frequently successful positions
            for pos in range(7):
                pos_key = f"pos_{pos}"
                if pos_key in self.accuracy_boosters['position_frequency']:
                    pos_freq = self.accuracy_boosters['position_frequency'][pos_key]
                    if pos_freq:
                        # Get most successful numbers at this position
                        best_numbers = sorted(pos_freq.items(), key=lambda x: x[1], reverse=True)[:5]
                        if best_numbers:
                            # Slightly bias toward successful numbers
                            successful_nums = [num for num, _ in best_numbers]
                            bias_value = np.mean(successful_nums)
                            mean_vals[pos] = 0.8 * mean_vals[pos] + 0.2 * bias_value
        
        for _ in range(n_predictions):
            # Generate multiple seed sequences to estimate variance
            n_samples = 100  # Number of samples for probability estimation
            all_predictions = []
            
            for _ in range(n_samples):
                # Generate a seed sequence based on learned patterns, constrained to 1-52
                seed_sequence = np.random.normal(mean_vals, std_vals)
                seed_sequence = np.clip(seed_sequence, 1, 52)
                
                # Scale the seed sequence
                if self.scaler is not None:
                    seed_scaled = self.scaler.transform(seed_sequence.reshape(1, -1))
                else:
                    seed_scaled = seed_sequence.reshape(1, -1)
                
                # Generate prediction
                if self.model is not None:
                    raw_prediction = self.model.predict(seed_scaled)[0]
                else:
                    raw_prediction = seed_sequence  # Fallback
                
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
            
            # Step 4: Select top 6 numbers by probability for highlighting
            number_prob_pairs = list(zip(final_prediction, probabilities))
            number_prob_pairs.sort(key=lambda x: x[1], reverse=True)  # Sort by probability
            
            # Take top 6 for highlighting
            top_6_pairs = number_prob_pairs[:6]
            final_6_numbers = [pair[0] for pair in top_6_pairs]
            final_6_probabilities = [pair[1] for pair in top_6_pairs]
            
            # Ensure final validation for duplicates in all 7 numbers
            final_prediction, probabilities = self._ensure_no_duplicates(final_prediction, probabilities)
            
            # Recalculate top 6 after duplicate removal
            number_prob_pairs = list(zip(final_prediction, probabilities))
            number_prob_pairs.sort(key=lambda x: x[1], reverse=True)
            top_6_pairs = number_prob_pairs[:6]
            final_6_numbers = [pair[0] for pair in top_6_pairs]
            final_6_probabilities = [pair[1] for pair in top_6_pairs]
            
            predictions.append({
                'numbers': final_6_numbers,  # Top 6 most probable for highlighting
                'probabilities': final_6_probabilities,  # Probabilities of top 6
                'overall_confidence': round(np.mean(final_6_probabilities), 1),
                'unique_numbers': len(set(final_prediction)) == 7,  # All 7 should be unique
                'all_7_numbers': final_prediction,  # All 7 numbers in sequence
                'all_7_probabilities': probabilities  # All 7 probabilities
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
                    # Emergency fallback (should never happen with 1-52 range and 7 numbers)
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
    
    def add_validation_data(self, predicted_sequence, actual_sequence, prediction_metadata=None):
        """
        Add validated prediction vs actual result for supervised retraining.
        """
        # Normalize data formats to ensure consistency
        def normalize_sequence(seq):
            if isinstance(seq, (list, tuple, np.ndarray)):
                seq_list = list(seq) if not isinstance(seq, list) else seq
                # Ensure all elements are integers and we have exactly 7 numbers
                if len(seq_list) == 7 and all(isinstance(x, (int, float, np.integer, np.floating)) for x in seq_list):
                    return [int(x) for x in seq_list]
            return None
        
        predicted_normalized = normalize_sequence(predicted_sequence)
        actual_normalized = normalize_sequence(actual_sequence)
        
        if predicted_normalized is None:
            raise ValueError(f"Invalid predicted sequence format: {predicted_sequence}")
        if actual_normalized is None:
            raise ValueError(f"Invalid actual sequence format: {actual_sequence}")
        
        validation_entry = {
            'predicted': predicted_normalized,
            'actual': actual_normalized,
            'timestamp': pd.Timestamp.now(),
            'matches': self._calculate_matches(predicted_normalized, actual_normalized),
            'metadata': prediction_metadata or {}
        }
        
        self.validation_data.append(validation_entry)
        return validation_entry
    
    def _calculate_matches(self, predicted, actual):
        """
        Calculate how many numbers match between prediction and actual result.
        """
        if not isinstance(predicted, list) or not isinstance(actual, list):
            return 0
        
        predicted_set = set(predicted)
        actual_set = set(actual)
        matches = len(predicted_set.intersection(actual_set))
        
        return {
            'count': matches,
            'percentage': round((matches / len(actual)) * 100, 1) if actual else 0,
            'matched_numbers': list(predicted_set.intersection(actual_set))
        }
    
    def get_validation_summary(self):
        """
        Get summary statistics from validation data.
        """
        if not self.validation_data:
            return {}
        
        match_counts = [entry['matches']['count'] for entry in self.validation_data]
        match_percentages = [entry['matches']['percentage'] for entry in self.validation_data]
        
        return {
            'total_validations': len(self.validation_data),
            'average_matches': round(np.mean(match_counts), 2),
            'best_matches': max(match_counts),
            'average_accuracy': round(np.mean(match_percentages), 2),
            'perfect_predictions': len([m for m in match_counts if m == 6]),  # 6 numbers match
            'improvement_trend': self._calculate_improvement_trend()
        }
    
    def _calculate_improvement_trend(self):
        """
        Calculate if model is improving over time based on validation data.
        """
        if len(self.validation_data) < 5:
            return "Insufficient data"
        
        # Compare first half vs second half of validation data
        mid_point = len(self.validation_data) // 2
        first_half_accuracy = np.mean([entry['matches']['percentage'] 
                                     for entry in self.validation_data[:mid_point]])
        second_half_accuracy = np.mean([entry['matches']['percentage'] 
                                      for entry in self.validation_data[mid_point:]])
        
        improvement = second_half_accuracy - first_half_accuracy
        
        if improvement > 5:
            return "Improving"
        elif improvement < -5:
            return "Declining"
        else:
            return "Stable"
    
    def retrain_with_validation_data(self, retrain_threshold=0.3):
        """
        Retrain the model using original training data plus validated predictions.
        Only retrain if we have sufficient validation data.
        """
        if not self.validation_data:
            raise ValueError("No validation data available for retraining")
        
        if len(self.validation_data) < 5:
            raise ValueError("Need at least 5 validation entries to retrain")
        
        # Calculate current model performance from validation data
        avg_accuracy = self.get_validation_summary()['average_accuracy']
        
        if avg_accuracy > 70:  # If already performing well, be more selective
            retrain_threshold = 0.5
        
        # Create enriched training dataset - ensure all data is in consistent format
        enriched_data = []
        
        # Add original training data with proper format validation
        for seq in self.original_training_data:
            if isinstance(seq, (list, tuple, np.ndarray)):
                # Convert to list and ensure it's a flat list of numbers
                seq_list = list(seq) if not isinstance(seq, list) else seq
                # Ensure we have exactly 7 numbers
                if len(seq_list) == 7 and all(isinstance(x, (int, float, np.integer, np.floating)) for x in seq_list):
                    enriched_data.append([int(x) for x in seq_list])
        
        # Add validated predictions that performed reasonably well
        good_predictions = []
        learning_pairs = []
        
        for entry in self.validation_data:
            predicted = entry['predicted']
            actual = entry['actual']
            match_percentage = entry['matches']['percentage']
            
            # Ensure proper format for actual results
            if isinstance(actual, (list, tuple, np.ndarray)):
                actual_list = list(actual) if not isinstance(actual, list) else actual
                if len(actual_list) == 7 and all(isinstance(x, (int, float, np.integer, np.floating)) for x in actual_list):
                    enriched_data.append([int(x) for x in actual_list])
            
            # If prediction was decent, add it as a learning example
            if match_percentage >= (retrain_threshold * 100):
                if isinstance(predicted, (list, tuple, np.ndarray)):
                    pred_list = list(predicted) if not isinstance(predicted, list) else predicted
                    if len(pred_list) == 7 and all(isinstance(x, (int, float, np.integer, np.floating)) for x in pred_list):
                        good_predictions.append([int(x) for x in pred_list])
                        # Create learning pair: use prediction as input, actual as target
                        learning_pairs.append((pred_list, actual_list))
        
        # Add good predictions to training data
        enriched_data.extend(good_predictions)
        
        # Store current model parameters for retraining with enhanced capabilities
        current_params = {
            'model_type': self.model_type,
            'hidden_layer_sizes': (500, 400, 300),  # Enhanced architecture for retraining
            'max_iter': min(4000, 2000 + (self.retraining_cycles * 500)),  # Increase iterations with each cycle
            'learning_rate_init': 0.001,
            'alpha': 0.0001,
            'solver': 'adam',
            'activation': 'relu'
        }
        
        # Track performance before retraining
        pre_retrain_score = avg_accuracy
        
        # Increment retraining cycle
        self.retraining_cycles += 1
        
        # Validate enriched data before training
        if not enriched_data:
            raise ValueError("No valid training data after enrichment - all sequences may be malformed")
        
        # Additional validation - ensure all sequences have the same length
        seq_lengths = [len(seq) for seq in enriched_data]
        if len(set(seq_lengths)) > 1:
            raise ValueError(f"Inconsistent sequence lengths detected: {set(seq_lengths)}. All sequences must have exactly 7 numbers.")
        
        # Ensure all sequences have exactly 7 numbers
        if seq_lengths[0] != 7:
            raise ValueError(f"All sequences must have exactly 7 numbers, but found sequences with {seq_lengths[0]} numbers")
        
        # Retrain the model
        try:
            # Extract non-nested parameters for train method
            train_params = {
                'model_type': current_params.get('model_type', 'Neural Network'),
                'hidden_layer_sizes': current_params.get('hidden_layer_sizes'),
                'max_iter': current_params.get('max_iter'),
                'learning_rate_init': current_params.get('learning_rate_init'),
                'alpha': current_params.get('alpha'),
                'solver': current_params.get('solver'),
                'activation': current_params.get('activation')
            }
            
            # Remove None values to avoid overriding defaults
            train_params = {k: v for k, v in train_params.items() if v is not None}
            
            results = self.train(enriched_data, **train_params)
            
            # Track performance improvement after retraining
            post_retrain_score = results.get('test_score', 0)
            improvement = post_retrain_score - (self.best_validation_score or 0)
            
            # Update best validation score if improved
            if self.best_validation_score is None or post_retrain_score > self.best_validation_score:
                self.best_validation_score = post_retrain_score
                self.model_version += 1  # Increment version on improvement
            
            # Track performance history
            self.performance_history.append({
                'cycle': self.retraining_cycles,
                'score': post_retrain_score,
                'improvement': improvement,
                'data_size': len(enriched_data),
                'validation_accuracy': avg_accuracy
            })
            
            # Log comprehensive retraining results
            results['retraining_info'] = {
                'cycle': self.retraining_cycles,
                'model_version': self.model_version,
                'original_data_size': len(self.original_training_data),
                'validation_data_used': len(good_predictions),
                'total_training_size': len(enriched_data),
                'validation_accuracy_before': pre_retrain_score,
                'validation_accuracy_after': avg_accuracy,
                'model_score_improvement': improvement,
                'learning_pairs_created': len(learning_pairs),
                'best_validation_score': self.best_validation_score,
                'performance_trend': self._calculate_improvement_trend()
            }
            
            return results
            
        except Exception as e:
            # Rollback retraining cycle count on failure
            self.retraining_cycles -= 1
            raise Exception(f"Retraining failed: {str(e)}")
    
    def get_model_info(self):
        """
        Get information about the trained model.
        """
        if not self.is_trained:
            return None
        
        model_info = {
            'model_type': self.model_type,
            'is_trained': self.is_trained,
            'training_history': self.training_history,
            'retraining_cycles': self.retraining_cycles,
            'original_data_size': len(self.original_training_data) if self.original_training_data else 0,
            'validation_data_size': len(self.validation_data),
            'supervised_sets_count': len(self.supervised_training_sets),
            'reinforcement_episodes': len(self.reinforcement_episodes)
        }
        
        # Add validation summary if available
        if self.validation_data:
            model_info['validation_summary'] = self.get_validation_summary()
        
        return model_info
    
    def create_supervised_training_sets(self, base_sequences, target_size=30):
        """
        Create supervised learning training sets with high-quality sequence pairs.
        Maintains 20-50 sets as requested by user.
        """
        if not base_sequences or len(base_sequences) < 10:
            raise ValueError("Need at least 10 base sequences to create supervised training sets")
        
        # Clear existing sets
        self.supervised_training_sets.clear()
        
        # Generate diverse training sets
        for i in range(min(50, max(20, target_size))):  # Ensure 20-50 sets
            training_set = {
                'id': f"supervised_set_{i+1}",
                'input_sequences': [],
                'target_sequences': [],
                'quality_score': 0.0,
                'pattern_type': None,
                'created_at': pd.Timestamp.now()
            }
            
            # Select base sequences for this set
            if len(base_sequences) >= 8:
                selected_indices = np.random.choice(len(base_sequences), 8, replace=False)
                selected_sequences = [base_sequences[idx] for idx in selected_indices]
            else:
                selected_sequences = base_sequences.copy()
            
            # Create input-target pairs using different strategies
            strategy = i % 4  # Rotate through 4 strategies
            
            if strategy == 0:  # Sequential pattern learning
                training_set['pattern_type'] = 'sequential'
                for j in range(len(selected_sequences) - 1):
                    training_set['input_sequences'].append(selected_sequences[j])
                    training_set['target_sequences'].append(selected_sequences[j + 1])
            
            elif strategy == 1:  # Statistical variation learning
                training_set['pattern_type'] = 'statistical'
                for seq in selected_sequences:
                    training_set['input_sequences'].append(seq)
                    # Create target by statistical analysis
                    target = self._generate_statistical_target(seq, base_sequences)
                    training_set['target_sequences'].append(target)
            
            elif strategy == 2:  # Position-based pattern learning
                training_set['pattern_type'] = 'positional'
                for seq in selected_sequences:
                    training_set['input_sequences'].append(seq)
                    # Create target based on position patterns
                    target = self._generate_positional_target(seq, base_sequences)
                    training_set['target_sequences'].append(target)
            
            else:  # Reinforcement learning guided targets
                training_set['pattern_type'] = 'reinforcement'
                for seq in selected_sequences:
                    training_set['input_sequences'].append(seq)
                    # Use RL-discovered patterns if available
                    target = self._generate_rl_guided_target(seq, base_sequences)
                    training_set['target_sequences'].append(target)
            
            # Calculate quality score
            training_set['quality_score'] = self._calculate_set_quality(training_set)
            
            self.supervised_training_sets.append(training_set)
        
        # Sort by quality and keep best performing sets
        self.supervised_training_sets.sort(key=lambda x: x['quality_score'], reverse=True)
        
        return len(self.supervised_training_sets)
    
    def _generate_statistical_target(self, input_seq, all_sequences):
        """Generate target sequence using statistical analysis."""
        # Analyze frequency patterns in all sequences
        position_stats = {}
        for pos in range(7):
            pos_numbers = [seq[pos] for seq in all_sequences]
            position_stats[pos] = {
                'mean': np.mean(pos_numbers),
                'std': np.std(pos_numbers),
                'mode': max(set(pos_numbers), key=pos_numbers.count)
            }
        
        # Generate target based on statistical patterns
        target = []
        for pos in range(7):
            # Use weighted combination of input and statistical patterns
            input_val = input_seq[pos]
            stat_mean = position_stats[pos]['mean']
            stat_std = position_stats[pos]['std']
            
            # Generate new value with slight bias toward statistical patterns
            noise = np.random.normal(0, stat_std * 0.3)
            new_val = (input_val * 0.6 + stat_mean * 0.4) + noise
            new_val = max(1, min(52, round(new_val)))
            target.append(int(new_val))
        
        return target
    
    def _generate_positional_target(self, input_seq, all_sequences):
        """Generate target based on positional patterns."""
        target = []
        
        for pos in range(7):
            # Find numbers that commonly appear at this position
            pos_numbers = [seq[pos] for seq in all_sequences]
            freq_dist = {}
            for num in pos_numbers:
                freq_dist[num] = freq_dist.get(num, 0) + 1
            
            # Select target number with probability proportional to frequency
            if freq_dist:
                numbers = list(freq_dist.keys())
                weights = list(freq_dist.values())
                selected = np.random.choice(numbers, p=np.array(weights)/sum(weights))
            else:
                selected = input_seq[pos]  # Fallback
            
            target.append(int(selected))
        
        return target
    
    def _generate_rl_guided_target(self, input_seq, all_sequences):
        """Generate target using reinforcement learning patterns."""
        if not self.reinforcement_episodes:
            # Fallback to statistical if no RL data
            return self._generate_statistical_target(input_seq, all_sequences)
        
        # Use successful RL episodes to guide target generation
        successful_episodes = [ep for ep in self.reinforcement_episodes if ep['reward'] > 3.0]
        
        if not successful_episodes:
            return self._generate_statistical_target(input_seq, all_sequences)
        
        # Generate target based on successful RL patterns
        target = []
        for pos in range(7):
            # Collect numbers from successful episodes at this position
            successful_numbers = [ep['predicted_sequence'][pos] for ep in successful_episodes 
                                if len(ep['predicted_sequence']) > pos]
            
            if successful_numbers:
                # Use weighted selection favoring more recent successes
                weights = [ep['reward'] for ep in successful_episodes[-len(successful_numbers):]]
                selected = np.random.choice(successful_numbers, 
                                          p=np.array(weights)/sum(weights))
            else:
                selected = input_seq[pos]  # Fallback
            
            target.append(int(selected))
        
        return target
    
    def _calculate_set_quality(self, training_set):
        """Calculate quality score for a training set."""
        if not training_set['input_sequences'] or not training_set['target_sequences']:
            return 0.0
        
        # Quality factors
        diversity_score = self._calculate_diversity_score(training_set['input_sequences'])
        pattern_consistency = self._calculate_pattern_consistency(
            training_set['input_sequences'], training_set['target_sequences'])
        size_score = min(1.0, len(training_set['input_sequences']) / 10.0)
        
        # Weighted combination
        quality = (diversity_score * 0.4 + pattern_consistency * 0.4 + size_score * 0.2)
        return quality
    
    def _calculate_diversity_score(self, sequences):
        """Calculate diversity score for sequences."""
        if not sequences or len(sequences) < 2:
            return 0.0
        
        # Calculate variance across all numbers
        all_numbers = [num for seq in sequences for num in seq]
        if not all_numbers:
            return 0.0
        
        # Normalize variance to 0-1 scale
        variance = np.var(all_numbers)
        max_variance = np.var(range(1, 53))  # Maximum possible variance for 1-52
        diversity = min(1.0, variance / max_variance)
        
        return diversity
    
    def _calculate_pattern_consistency(self, input_seqs, target_seqs):
        """Calculate consistency of patterns between input and target sequences."""
        if len(input_seqs) != len(target_seqs) or not input_seqs:
            return 0.0
        
        consistency_scores = []
        for inp, tgt in zip(input_seqs, target_seqs):
            # Measure how well target follows patterns in input
            correlation = np.corrcoef(inp, tgt)[0, 1] if len(inp) == len(tgt) else 0
            # Handle NaN correlation
            if np.isnan(correlation):
                correlation = 0
            consistency_scores.append(abs(correlation))
        
        return np.mean(consistency_scores) if consistency_scores else 0.0
    
    def add_reinforcement_episode(self, predicted_sequence, actual_sequence, 
                                 prediction_confidence=None, metadata=None):
        """
        Add a reinforcement learning episode with reward calculation.
        """
        # Calculate reward based on match quality
        matches = self._calculate_matches(predicted_sequence, actual_sequence)
        match_count = matches['exact_matches']
        
        # Determine reward
        if match_count == 7:
            reward = self.reward_system['exact_match']
        elif match_count == 6:
            reward = self.reward_system['partial_match_6']
        elif match_count == 5:
            reward = self.reward_system['partial_match_5']
        elif match_count == 4:
            reward = self.reward_system['partial_match_4']
        elif match_count == 3:
            reward = self.reward_system['partial_match_3']
        else:
            reward = self.reward_system['low_match']
        
        # Boost reward if prediction had high confidence
        if prediction_confidence and prediction_confidence > self.confidence_threshold:
            reward *= 1.2  # 20% boost for confident predictions
        
        episode = {
            'predicted_sequence': predicted_sequence,
            'actual_sequence': actual_sequence,
            'reward': reward,
            'match_count': match_count,
            'confidence': prediction_confidence,
            'timestamp': pd.Timestamp.now(),
            'metadata': metadata or {}
        }
        
        self.reinforcement_episodes.append(episode)
        
        # Save to database if enabled
        if self.continuous_learning_enabled:
            try:
                self.db.add_validation_result(predicted_sequence, actual_sequence, prediction_confidence)
            except Exception as e:
                print(f"Error saving validation result to database: {e}")
        
        # Keep only recent episodes (last 100 for memory efficiency)
        if len(self.reinforcement_episodes) > 100:
            self.reinforcement_episodes = self.reinforcement_episodes[-100:]
        
        # Update pattern memory based on successful episodes
        if reward > 1.0:  # Only learn from reasonably successful episodes
            self._update_pattern_memory(predicted_sequence, actual_sequence, reward)
            # Save pattern learning to database
            if self.continuous_learning_enabled:
                self._save_pattern_learning_to_db()
        
        return episode
    
    def _update_pattern_memory(self, predicted_sequence, actual_sequence, reward):
        """Update pattern memory with successful patterns."""
        # Update position frequency patterns
        for pos, (pred_num, actual_num) in enumerate(zip(predicted_sequence, actual_sequence)):
            pos_key = f"pos_{pos}"
            if pos_key not in self.accuracy_boosters['position_frequency']:
                self.accuracy_boosters['position_frequency'][pos_key] = {}
            
            # Record successful numbers at this position
            if actual_num not in self.accuracy_boosters['position_frequency'][pos_key]:
                self.accuracy_boosters['position_frequency'][pos_key][actual_num] = 0
            self.accuracy_boosters['position_frequency'][pos_key][actual_num] += reward
        
        # Update sequence patterns
        seq_pattern = tuple(actual_sequence)
        if seq_pattern not in self.accuracy_boosters['sequence_patterns']:
            self.accuracy_boosters['sequence_patterns'][seq_pattern] = 0
        self.accuracy_boosters['sequence_patterns'][seq_pattern] += reward
        
        # Update number relationships (pairs)
        for i in range(len(actual_sequence) - 1):
            for j in range(i + 1, len(actual_sequence)):
                pair = tuple(sorted([actual_sequence[i], actual_sequence[j]]))
                if pair not in self.accuracy_boosters['number_relationships']:
                    self.accuracy_boosters['number_relationships'][pair] = 0
                self.accuracy_boosters['number_relationships'][pair] += reward
    
    def get_reinforcement_summary(self):
        """Get summary of reinforcement learning performance."""
        if not self.reinforcement_episodes:
            return {'message': 'No reinforcement learning episodes recorded'}
        
        episodes = self.reinforcement_episodes
        total_episodes = len(episodes)
        total_reward = sum(ep['reward'] for ep in episodes)
        avg_reward = total_reward / total_episodes
        
        # Performance by match count
        match_distribution = {}
        for ep in episodes:
            count = ep['match_count']
            match_distribution[count] = match_distribution.get(count, 0) + 1
        
        # Recent performance trend (last 10 episodes)
        recent_episodes = episodes[-10:] if len(episodes) >= 10 else episodes
        recent_avg_reward = sum(ep['reward'] for ep in recent_episodes) / len(recent_episodes)
        
        # Success rate (episodes with positive reward)
        successful_episodes = [ep for ep in episodes if ep['reward'] > 0]
        success_rate = len(successful_episodes) / total_episodes * 100
        
        return {
            'total_episodes': total_episodes,
            'total_reward': total_reward,
            'average_reward': avg_reward,
            'recent_average_reward': recent_avg_reward,
            'success_rate': success_rate,
            'match_distribution': match_distribution,
            'best_episode': max(episodes, key=lambda x: x['reward']) if episodes else None,
            'pattern_discoveries': len(self.accuracy_boosters['sequence_patterns']),
            'position_insights': len(self.accuracy_boosters['position_frequency'])
        }
    
    def sync_with_database(self):
        """Sync model data with database for continuous learning"""
        if not self.continuous_learning_enabled:
            return
        
        try:
            # Load training data from database
            db_sequences = self.db.get_all_training_sequences()
            if db_sequences:
                self.original_training_data = db_sequences
            
            # Load validation results for reinforcement learning
            validation_results = self.db.get_recent_validation_results()
            for result in validation_results:
                episode = {
                    'predicted_sequence': result['predicted_sequence'],
                    'actual_sequence': result['actual_sequence'],
                    'reward': result['reward'],
                    'match_count': result['matches'],
                    'confidence': result['confidence'],
                    'timestamp': result['timestamp']
                }
                if episode not in self.reinforcement_episodes:
                    self.reinforcement_episodes.append(episode)
            
            # Keep only recent episodes for memory efficiency
            if len(self.reinforcement_episodes) > 100:
                self.reinforcement_episodes = self.reinforcement_episodes[-100:]
            
            # Load supervised training sets
            supervised_sets = self.db.get_supervised_training_sets()
            if supervised_sets:
                self.supervised_training_sets = supervised_sets
            
            # Load learned patterns
            patterns = self.db.get_pattern_learning()
            if patterns:
                # Update accuracy boosters with database patterns
                for key, pattern_data in patterns.items():
                    if 'position_frequency' in key:
                        pos = int(key.split('_')[-1]) if key.split('_')[-1].isdigit() else 0
                        pos_key = f"pos_{pos}"
                        if pos_key not in self.accuracy_boosters['position_frequency']:
                            self.accuracy_boosters['position_frequency'][pos_key] = {}
                        self.accuracy_boosters['position_frequency'][pos_key].update(
                            pattern_data['pattern_data'])
            
            print(f"Synced with database: {len(db_sequences)} sequences, {len(validation_results)} validations")
            
        except Exception as e:
            print(f"Error syncing with database: {e}")
    
    def save_training_data_to_db(self, sequences, source='manual'):
        """Save training data to database"""
        if not self.continuous_learning_enabled:
            return 0
        
        try:
            return self.db.add_training_sequences(sequences, source)
        except Exception as e:
            print(f"Error saving training data: {e}")
            return 0
    
    def auto_create_supervised_sets(self):
        """Automatically create supervised training sets from database data"""
        if not self.continuous_learning_enabled:
            return 0
        
        try:
            # Get all training sequences from database
            sequences = self.db.get_all_training_sequences()
            if len(sequences) >= 10:
                # Create supervised training sets
                sets_created = self.create_supervised_training_sets(sequences, 35)
                
                # Save to database
                if self.supervised_training_sets:
                    self.db.save_supervised_training_sets(self.supervised_training_sets)
                
                return sets_created
            return 0
        except Exception as e:
            print(f"Error auto-creating supervised sets: {e}")
            return 0
    
    def continuous_learning_retrain(self):
        """Perform continuous learning retraining based on database insights"""
        if not self.continuous_learning_enabled:
            return None
        
        try:
            # Get learning insights from database
            insights = self.db.get_learning_insights()
            
            if insights.get('status') in ['no_data', 'error']:
                return None
            
            if not insights.get('learning_ready'):
                return {'message': 'Not enough validation data for retraining'}
            
            # Use database data for training
            sequences = self.db.get_all_training_sequences()
            if not sequences or len(sequences) < 10:
                return {'message': 'Insufficient training data in database'}
            
            # Get successful patterns from validation results
            successful_patterns = insights.get('successful_patterns', [])
            
            # Enhanced training data with successful patterns
            enhanced_sequences = sequences.copy()
            if successful_patterns:
                # Add successful patterns as additional training data
                enhanced_sequences.extend(successful_patterns[-20:])  # Add last 20 successful patterns
            
            # Retrain model with enhanced data
            results = self.train(enhanced_sequences, 
                               model_type=self.model_type or 'Neural Network',
                               hidden_layer_sizes=(500, 400, 300),
                               max_iter=3000)
            
            # Save performance to database
            self.db.save_model_performance(
                model_version=self.model_version,
                training_size=len(enhanced_sequences),
                test_score=results.get('test_score', 0),
                mae=results.get('mae', 0),
                accuracy_improvement=insights.get('recent_accuracy', 0) - insights.get('avg_accuracy', 0),
                retraining_cycles=self.retraining_cycles,
                metadata={
                    'insights': insights,
                    'successful_patterns_used': len(successful_patterns),
                    'continuous_learning': True
                }
            )
            
            # Update pattern learning in database
            self._save_pattern_learning_to_db()
            
            return {
                **results,
                'continuous_learning_info': {
                    'insights': insights,
                    'enhanced_data_size': len(enhanced_sequences),
                    'original_data_size': len(sequences),
                    'patterns_used': len(successful_patterns)
                }
            }
            
        except Exception as e:
            print(f"Error in continuous learning retrain: {e}")
            return {'error': str(e)}
    
    def _save_pattern_learning_to_db(self):
        """Save learned patterns to database"""
        if not self.continuous_learning_enabled:
            return
        
        try:
            # Save position frequency patterns
            for pos_key, freq_data in self.accuracy_boosters['position_frequency'].items():
                position = int(pos_key.split('_')[1]) if '_' in pos_key else 0
                self.db.update_pattern_learning(
                    pattern_type='position_frequency',
                    position=position,
                    pattern_data=freq_data,
                    success_weight=sum(freq_data.values()) / len(freq_data) if freq_data else 0
                )
            
            # Save sequence patterns
            if self.accuracy_boosters['sequence_patterns']:
                self.db.update_pattern_learning(
                    pattern_type='sequence_patterns',
                    position=0,
                    pattern_data=dict(list(self.accuracy_boosters['sequence_patterns'].items())[:50]),  # Top 50 patterns
                    success_weight=len(self.accuracy_boosters['sequence_patterns'])
                )
            
            # Save number relationships
            if self.accuracy_boosters['number_relationships']:
                relationships_data = {}
                for pair, weight in list(self.accuracy_boosters['number_relationships'].items())[:100]:
                    relationships_data[f"{pair[0]}-{pair[1]}"] = weight
                
                self.db.update_pattern_learning(
                    pattern_type='number_relationships',
                    position=0,
                    pattern_data=relationships_data,
                    success_weight=len(relationships_data)
                )
            
        except Exception as e:
            print(f"Error saving pattern learning to database: {e}")
    
    def get_database_stats(self):
        """Get database statistics for monitoring"""
        if not self.continuous_learning_enabled:
            return {'status': 'disabled'}
        
        try:
            return self.db.get_database_stats()
        except Exception as e:
            return {'error': str(e)}
    
    def save_prediction_to_db(self, predicted_sequence, confidence_scores=None, overall_confidence=None):
        """Save prediction to database"""
        if not self.continuous_learning_enabled:
            return None
        
        try:
            return self.db.save_prediction(
                predicted_sequence, confidence_scores, overall_confidence, self.model_version)
        except Exception as e:
            print(f"Error saving prediction to database: {e}")
            return None
