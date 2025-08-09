import os
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, Column, Integer, Float, DateTime, String, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.dialects.postgresql import ARRAY
from datetime import datetime
import json
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

Base = declarative_base()

class TrainingSequence(Base):
    """Store training sequences"""
    __tablename__ = 'training_sequences'
    
    id = Column(Integer, primary_key=True)
    sequence = Column(ARRAY(Integer), nullable=False)  # Array of 7 integers
    source = Column(String(50), default='manual')  # manual, csv_upload, scraping
    created_at = Column(DateTime, default=datetime.utcnow)
    quality_score = Column(Float, default=1.0)
    is_active = Column(Boolean, default=True)

class PredictionHistory(Base):
    """Store prediction history for learning"""
    __tablename__ = 'prediction_history'
    
    id = Column(Integer, primary_key=True)
    predicted_sequence = Column(ARRAY(Integer), nullable=False)
    confidence_scores = Column(ARRAY(Float))
    overall_confidence = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    model_version = Column(Integer, default=1)
    
class ValidationResult(Base):
    """Store validation results for reinforcement learning"""
    __tablename__ = 'validation_results'
    
    id = Column(Integer, primary_key=True)
    prediction_id = Column(Integer)
    predicted_sequence = Column(ARRAY(Integer), nullable=False)
    actual_sequence = Column(ARRAY(Integer), nullable=False)
    matches = Column(Integer)
    accuracy_percentage = Column(Float)
    reward = Column(Float)
    confidence = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    
class SupervisedTrainingSet(Base):
    """Store supervised learning training sets"""
    __tablename__ = 'supervised_training_sets'
    
    id = Column(Integer, primary_key=True)
    set_name = Column(String(100), nullable=False)
    pattern_type = Column(String(50))  # sequential, statistical, positional, reinforcement
    input_sequences = Column(Text)  # JSON array of sequences
    target_sequences = Column(Text)  # JSON array of sequences
    quality_score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    is_active = Column(Boolean, default=True)

class ModelPerformance(Base):
    """Track model performance over time"""
    __tablename__ = 'model_performance'
    
    id = Column(Integer, primary_key=True)
    model_version = Column(Integer, nullable=False)
    training_data_size = Column(Integer)
    test_score = Column(Float)
    mae = Column(Float)
    accuracy_improvement = Column(Float)
    retraining_cycles = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    model_metadata = Column(Text)  # JSON metadata

class PatternLearning(Base):
    """Store learned patterns for accuracy improvement"""
    __tablename__ = 'pattern_learning'
    
    id = Column(Integer, primary_key=True)
    pattern_type = Column(String(50))  # position_frequency, sequence_patterns, number_relationships
    position = Column(Integer)  # For position-based patterns
    pattern_data = Column(Text)  # JSON data of the pattern
    success_weight = Column(Float, default=1.0)
    last_updated = Column(DateTime, default=datetime.utcnow)

class DatabaseManager:
    def __init__(self):
        self.database_url = os.getenv('DATABASE_URL')
        if not self.database_url:
            raise ValueError("DATABASE_URL environment variable not set")
        
        self.engine = create_engine(self.database_url)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        
        # Create tables
        self.create_tables()
    
    def create_tables(self):
        """Create all database tables"""
        try:
            Base.metadata.create_all(bind=self.engine)
            logger.info("Database tables created successfully")
        except Exception as e:
            logger.error(f"Error creating tables: {str(e)}")
            raise
    
    def get_session(self):
        """Get database session"""
        return self.SessionLocal()
    
    # Training Sequences Operations
    def add_training_sequences(self, sequences, source='manual'):
        """Add multiple training sequences to database"""
        session = self.get_session()
        try:
            added_count = 0
            for seq in sequences:
                if len(seq) == 7:  # Ensure 7 numbers
                    # Check if sequence already exists
                    existing = session.query(TrainingSequence).filter_by(sequence=seq).first()
                    if not existing:
                        training_seq = TrainingSequence(
                            sequence=seq,
                            source=source,
                            quality_score=self._calculate_sequence_quality(seq, sequences)
                        )
                        session.add(training_seq)
                        added_count += 1
            
            session.commit()
            logger.info(f"Added {added_count} new training sequences")
            return added_count
        except Exception as e:
            session.rollback()
            logger.error(f"Error adding training sequences: {str(e)}")
            raise
        finally:
            session.close()
    
    def get_all_training_sequences(self, active_only=True):
        """Get all training sequences from database"""
        session = self.get_session()
        try:
            query = session.query(TrainingSequence)
            if active_only:
                query = query.filter_by(is_active=True)
            
            sequences = query.order_by(TrainingSequence.created_at.desc()).all()
            return [seq.sequence for seq in sequences]
        except Exception as e:
            logger.error(f"Error getting training sequences: {str(e)}")
            return []
        finally:
            session.close()
    
    def get_training_sequences_count(self):
        """Get count of training sequences"""
        session = self.get_session()
        try:
            count = session.query(TrainingSequence).filter_by(is_active=True).count()
            return count
        except Exception as e:
            logger.error(f"Error getting sequence count: {str(e)}")
            return 0
        finally:
            session.close()
    
    # Prediction History Operations
    def save_prediction(self, predicted_sequence, confidence_scores=None, overall_confidence=None, model_version=1):
        """Save prediction to database"""
        session = self.get_session()
        try:
            prediction = PredictionHistory(
                predicted_sequence=predicted_sequence,
                confidence_scores=confidence_scores,
                overall_confidence=overall_confidence,
                model_version=model_version
            )
            session.add(prediction)
            session.commit()
            
            logger.info(f"Saved prediction: {predicted_sequence}")
            return prediction.id
        except Exception as e:
            session.rollback()
            logger.error(f"Error saving prediction: {str(e)}")
            raise
        finally:
            session.close()
    
    # Validation Results Operations
    def add_validation_result(self, predicted_sequence, actual_sequence, prediction_confidence=None):
        """Add validation result for reinforcement learning"""
        session = self.get_session()
        try:
            # Calculate matches and accuracy
            matches = sum(1 for pred, actual in zip(predicted_sequence, actual_sequence) if pred == actual)
            accuracy = (matches / 7) * 100
            
            # Calculate reward
            reward = self._calculate_reward(matches, prediction_confidence)
            
            validation = ValidationResult(
                predicted_sequence=predicted_sequence,
                actual_sequence=actual_sequence,
                matches=matches,
                accuracy_percentage=accuracy,
                reward=reward,
                confidence=prediction_confidence or 0.5
            )
            session.add(validation)
            session.commit()
            
            logger.info(f"Added validation result: {matches}/7 matches, reward: {reward}")
            return validation.id
        except Exception as e:
            session.rollback()
            logger.error(f"Error adding validation result: {str(e)}")
            raise
        finally:
            session.close()
    
    def get_recent_validation_results(self, limit=100):
        """Get recent validation results for learning"""
        session = self.get_session()
        try:
            results = session.query(ValidationResult).order_by(
                ValidationResult.created_at.desc()).limit(limit).all()
            
            return [{
                'predicted_sequence': result.predicted_sequence,
                'actual_sequence': result.actual_sequence,
                'matches': result.matches,
                'accuracy': result.accuracy_percentage,
                'reward': result.reward,
                'confidence': result.confidence,
                'timestamp': result.created_at
            } for result in results]
        except Exception as e:
            logger.error(f"Error getting validation results: {str(e)}")
            return []
        finally:
            session.close()
    
    # Supervised Training Sets Operations
    def save_supervised_training_sets(self, training_sets):
        """Save supervised learning training sets"""
        session = self.get_session()
        try:
            saved_count = 0
            for training_set in training_sets:
                supervised_set = SupervisedTrainingSet(
                    set_name=training_set.get('id', f'set_{saved_count+1}'),
                    pattern_type=training_set.get('pattern_type', 'unknown'),
                    input_sequences=json.dumps(training_set.get('input_sequences', [])),
                    target_sequences=json.dumps(training_set.get('target_sequences', [])),
                    quality_score=training_set.get('quality_score', 0.0)
                )
                session.add(supervised_set)
                saved_count += 1
            
            session.commit()
            logger.info(f"Saved {saved_count} supervised training sets")
            return saved_count
        except Exception as e:
            session.rollback()
            logger.error(f"Error saving supervised training sets: {str(e)}")
            raise
        finally:
            session.close()
    
    def get_supervised_training_sets(self, limit=50):
        """Get supervised training sets from database"""
        session = self.get_session()
        try:
            sets = session.query(SupervisedTrainingSet).filter_by(is_active=True).order_by(
                SupervisedTrainingSet.quality_score.desc()).limit(limit).all()
            
            training_sets = []
            for training_set in sets:
                training_sets.append({
                    'id': training_set.set_name,
                    'pattern_type': training_set.pattern_type,
                    'input_sequences': json.loads(training_set.input_sequences),
                    'target_sequences': json.loads(training_set.target_sequences),
                    'quality_score': training_set.quality_score,
                    'created_at': training_set.created_at
                })
            
            return training_sets
        except Exception as e:
            logger.error(f"Error getting supervised training sets: {str(e)}")
            return []
        finally:
            session.close()
    
    # Model Performance Tracking
    def save_model_performance(self, model_version, training_size, test_score, mae, 
                              accuracy_improvement=0.0, retraining_cycles=0, metadata=None):
        """Save model performance metrics"""
        session = self.get_session()
        try:
            performance = ModelPerformance(
                model_version=model_version,
                training_data_size=training_size,
                test_score=test_score,
                mae=mae,
                accuracy_improvement=accuracy_improvement,
                retraining_cycles=retraining_cycles,
                model_metadata=json.dumps(metadata) if metadata else None
            )
            session.add(performance)
            session.commit()
            
            logger.info(f"Saved model performance for version {model_version}")
        except Exception as e:
            session.rollback()
            logger.error(f"Error saving model performance: {str(e)}")
            raise
        finally:
            session.close()
    
    def get_model_performance_history(self, limit=50):
        """Get model performance history"""
        session = self.get_session()
        try:
            history = session.query(ModelPerformance).order_by(
                ModelPerformance.created_at.desc()).limit(limit).all()
            
            return [{
                'model_version': perf.model_version,
                'training_data_size': perf.training_data_size,
                'test_score': perf.test_score,
                'mae': perf.mae,
                'accuracy_improvement': perf.accuracy_improvement,
                'retraining_cycles': perf.retraining_cycles,
                'created_at': perf.created_at,
                'metadata': json.loads(perf.model_metadata) if perf.model_metadata else {}
            } for perf in history]
        except Exception as e:
            logger.error(f"Error getting performance history: {str(e)}")
            return []
        finally:
            session.close()
    
    # Pattern Learning Operations
    def update_pattern_learning(self, pattern_type, position, pattern_data, success_weight):
        """Update learned patterns for accuracy improvement"""
        session = self.get_session()
        try:
            # Check if pattern exists
            existing = session.query(PatternLearning).filter_by(
                pattern_type=pattern_type, position=position).first()
            
            if existing:
                existing.pattern_data = json.dumps(pattern_data)
                existing.success_weight = success_weight
                existing.last_updated = datetime.utcnow()
            else:
                pattern = PatternLearning(
                    pattern_type=pattern_type,
                    position=position,
                    pattern_data=json.dumps(pattern_data),
                    success_weight=success_weight
                )
                session.add(pattern)
            
            session.commit()
            logger.info(f"Updated pattern learning: {pattern_type}")
        except Exception as e:
            session.rollback()
            logger.error(f"Error updating pattern learning: {str(e)}")
            raise
        finally:
            session.close()
    
    def get_pattern_learning(self, pattern_type=None):
        """Get learned patterns"""
        session = self.get_session()
        try:
            query = session.query(PatternLearning)
            if pattern_type:
                query = query.filter_by(pattern_type=pattern_type)
            
            patterns = query.all()
            
            result = {}
            for pattern in patterns:
                key = f"{pattern.pattern_type}_{pattern.position}" if pattern.position else pattern.pattern_type
                result[key] = {
                    'pattern_data': json.loads(pattern.pattern_data),
                    'success_weight': pattern.success_weight,
                    'last_updated': pattern.last_updated
                }
            
            return result
        except Exception as e:
            logger.error(f"Error getting pattern learning: {str(e)}")
            return {}
        finally:
            session.close()
    
    # Continuous Learning Operations
    def get_learning_insights(self):
        """Get insights for continuous learning"""
        session = self.get_session()
        try:
            # Get validation statistics
            validation_stats = session.query(ValidationResult).all()
            
            if not validation_stats:
                return {'status': 'no_data'}
            
            total_validations = len(validation_stats)
            avg_accuracy = np.mean([v.accuracy_percentage for v in validation_stats])
            avg_reward = np.mean([v.reward for v in validation_stats])
            recent_accuracy = np.mean([v.accuracy_percentage for v in validation_stats[-10:]])
            
            # Get successful patterns
            successful_validations = [v for v in validation_stats if v.reward > 1.0]
            successful_sequences = [v.predicted_sequence for v in successful_validations]
            
            insights = {
                'total_validations': total_validations,
                'avg_accuracy': avg_accuracy,
                'avg_reward': avg_reward,
                'recent_accuracy': recent_accuracy,
                'successful_patterns': successful_sequences[-20:] if successful_sequences else [],
                'improvement_trend': 'improving' if recent_accuracy > avg_accuracy else 'declining',
                'learning_ready': total_validations >= 5
            }
            
            return insights
        except Exception as e:
            logger.error(f"Error getting learning insights: {str(e)}")
            return {'status': 'error'}
        finally:
            session.close()
    
    # Helper Methods
    def _calculate_sequence_quality(self, sequence, all_sequences):
        """Calculate quality score for a sequence based on diversity"""
        try:
            if not all_sequences or len(all_sequences) < 2:
                return 1.0
            
            # Calculate variance from other sequences
            all_numbers = [num for seq in all_sequences for num in seq]
            seq_variance = np.var(sequence)
            overall_variance = np.var(all_numbers)
            
            # Normalize quality score
            if overall_variance == 0:
                return 1.0
            
            quality = min(2.0, seq_variance / overall_variance)
            return max(0.1, quality)
        except:
            return 1.0
    
    def _calculate_reward(self, matches, confidence=None):
        """Calculate reward for reinforcement learning"""
        reward_map = {7: 10.0, 6: 8.0, 5: 5.0, 4: 3.0, 3: 1.0}
        base_reward = reward_map.get(matches, -0.5)
        
        # Boost reward for high confidence predictions
        if confidence and confidence > 0.7:
            base_reward *= 1.2
        
        return base_reward
    
    def clear_all_data(self):
        """Clear all data from database (use with caution)"""
        session = self.get_session()
        try:
            session.query(TrainingSequence).delete()
            session.query(PredictionHistory).delete()
            session.query(ValidationResult).delete()
            session.query(SupervisedTrainingSet).delete()
            session.query(ModelPerformance).delete()
            session.query(PatternLearning).delete()
            session.commit()
            logger.info("Cleared all database data")
        except Exception as e:
            session.rollback()
            logger.error(f"Error clearing database: {str(e)}")
            raise
        finally:
            session.close()
    
    def get_database_stats(self):
        """Get database statistics"""
        session = self.get_session()
        try:
            stats = {
                'training_sequences': session.query(TrainingSequence).filter_by(is_active=True).count(),
                'predictions': session.query(PredictionHistory).count(),
                'validations': session.query(ValidationResult).count(),
                'supervised_sets': session.query(SupervisedTrainingSet).filter_by(is_active=True).count(),
                'performance_records': session.query(ModelPerformance).count(),
                'learned_patterns': session.query(PatternLearning).count()
            }
            return stats
        except Exception as e:
            logger.error(f"Error getting database stats: {str(e)}")
            return {}
        finally:
            session.close()