# model_handler.py (Enhanced Version)
import pandas as pd
import numpy as np
import joblib
import logging
from typing import Tuple, Optional, Dict, Any
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Try to import TensorFlow with fallback
try:
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("Warning: TensorFlow not available. LSTM functionality will be disabled.")

# Try to import TA library with fallback
try:
    from ta import add_all_ta_features
    TA_AVAILABLE = True
except ImportError:
    TA_AVAILABLE = False
    print("Warning: TA library not available. Technical indicators will be limited.")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class HybridModel:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.rf_model = None
        self.scaler = None
        self.lstm_model = None
        self.feature_names = config.get('feature_names', [])
        self.model_loaded = False
        self.last_prediction_time = None
        self.prediction_latency = 0
        self.prediction_count = 0
        
        # Initialize models
        self._load_models()
        
        # Validate that all required components are loaded
        if self.rf_model and self.scaler:
            self.model_loaded = True
            logger.info("Hybrid model initialized successfully")
        else:
            logger.error("Failed to initialize hybrid model")
    
    def _load_models(self) -> None:
        """Load all required models with error handling"""
        try:
            # Load Random Forest model
            rf_path = self.config.get('rf_model_path')
            if rf_path and Path(rf_path).exists():
                self.rf_model = joblib.load(rf_path)
                logger.info(f"Loaded Random Forest model from {rf_path}")
            else:
                logger.warning(f"Random Forest model path not found: {rf_path}")
            
            # Load scaler
            scaler_path = self.config.get('scaler_path')
            if scaler_path and Path(scaler_path).exists():
                self.scaler = joblib.load(scaler_path)
                logger.info(f"Loaded scaler from {scaler_path}")
            else:
                logger.warning(f"Scaler path not found: {scaler_path}")
            
            # Load LSTM model if TensorFlow is available
            if TENSORFLOW_AVAILABLE:
                lstm_weights_path = self.config.get('lstm_weights_path')
                lstm_model_path = self.config.get('lstm_model_path')
                
                # Try to load full model first, then weights if available
                if lstm_model_path and Path(lstm_model_path).exists():
                    self.lstm_model = load_model(lstm_model_path)
                    logger.info(f"Loaded LSTM model from {lstm_model_path}")
                elif lstm_weights_path and Path(lstm_weights_path).exists():
                    self.lstm_model = self._build_lstm()
                    self.lstm_model.load_weights(lstm_weights_path)
                    logger.info(f"Loaded LSTM weights from {lstm_weights_path}")
                else:
                    logger.warning("LSTM model/weights not found, LSTM predictions disabled")
            else:
                logger.warning("TensorFlow not available, LSTM predictions disabled")
                
        except Exception as e:
            logger.error(f"Error loading models: {e}")
    
    def _build_lstm(self) -> Sequential:
        """Build LSTM model architecture"""
        model = Sequential([
            LSTM(64, input_shape=(len(self.feature_names), 1), return_sequences=True, 
                 dropout=0.2, recurrent_dropout=0.2),
            BatchNormalization(),
            LSTM(32, dropout=0.2, recurrent_dropout=0.2),
            BatchNormalization(),
            Dense(16, activation='relu'),
            Dropout(0.3),
            Dense(3, activation='softmax')  # 3 outputs for Short, Long, Hold
        ])
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        return model
    
    def process_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators and prepare features for prediction"""
        start_time = time.time()
        
        try:
            # Create a copy to avoid modifying the original dataframe
            processed_df = df.copy()
            
            # Add technical indicators if TA library is available
            if TA_AVAILABLE and len(processed_df) > 0:
                try:
                    # Ensure we have required columns
                    required_cols = ['open', 'high', 'low', 'close', 'volume']
                    if all(col in processed_df.columns for col in required_cols):
                        processed_df = add_all_ta_features(
                            processed_df, 
                            open="open", 
                            high="high", 
                            low="low", 
                            close="close", 
                            volume="volume", 
                            fillna=True
                        )
                    else:
                        logger.warning("Missing required columns for TA indicators")
                except Exception as e:
                    logger.error(f"Error adding TA indicators: {e}")
            
            # Add custom features
            processed_df = self._add_custom_features(processed_df)
            
            # Ensure all required features exist
            processed_df = self._ensure_feature_columns(processed_df)
            
            # Handle NaN values
            processed_df = processed_df.fillna(0)
            
            # Select only the features the model was trained on
            if self.feature_names:
                missing_features = set(self.feature_names) - set(processed_df.columns)
                if missing_features:
                    logger.warning(f"Missing features: {missing_features}")
                
                # Keep only the features we need
                available_features = [f for f in self.feature_names if f in processed_df.columns]
                processed_df = processed_df[available_features]
            
            latency = time.time() - start_time
            logger.debug(f"Feature processing completed in {latency:.4f}s")
            
            return processed_df
            
        except Exception as e:
            logger.error(f"Error in process_features: {e}")
            return pd.DataFrame()
    
    def _add_custom_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add custom features beyond standard TA indicators"""
        try:
            # Price momentum features
            if 'close' in df.columns:
                df['returns'] = df['close'].pct_change()
                df['volatility_20'] = df['returns'].rolling(window=20).std() * np.sqrt(365)
                df['volatility_50'] = df['returns'].rolling(window=50).std() * np.sqrt(365)
                df['price_trend_20'] = df['close'].rolling(window=20).mean() / df['close'] - 1
                df['price_trend_50'] = df['close'].rolling(window=50).mean() / df['close'] - 1
            
            # Volume features
            if 'volume' in df.columns:
                df['volume_ma_20'] = df['volume'].rolling(window=20).mean()
                df['volume_ratio'] = df['volume'] / df['volume_ma_20'].replace(0, 1)
                df['volume_zscore'] = (df['volume'] - df['volume'].rolling(20).mean()) / df['volume'].rolling(20).std().replace(0, 1)
            
            # Spread features (if available)
            if all(col in df.columns for col in ['high', 'low']):
                df['daily_range'] = (df['high'] - df['low']) / df['close'].replace(0, 1)
                df['range_ratio'] = df['daily_range'] / df['daily_range'].rolling(20).mean().replace(0, 1)
            
            return df
            
        except Exception as e:
            logger.error(f"Error adding custom features: {e}")
            return df
    
    def _ensure_feature_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure all required feature columns exist in the dataframe"""
        if not self.feature_names:
            return df
            
        for feature in self.feature_names:
            if feature not in df.columns:
                # Try to create common features that might be missing
                if feature == 'volatility_ratio' and 'close' in df.columns:
                    df[feature] = df['close'].pct_change().rolling(20).std() * np.sqrt(365)
                elif feature == 'momentum' and 'close' in df.columns:
                    df[feature] = df['close'] / df['close'].shift(10) - 1
                elif feature == 'volume_ma_ratio' and 'volume' in df.columns:
                    df[feature] = df['volume'] / df['volume'].rolling(20).mean().replace(0, 1)
                else:
                    # Fill with zeros as last resort
                    df[feature] = 0
                    logger.debug(f"Added missing feature {feature} with zeros")
        
        return df
    
    def predict(self, features: pd.DataFrame) -> Tuple[float, float, Dict[str, Any]]:
        """
        Returns (long_probability, short_probability, metadata)
        
        Parameters:
        features: DataFrame with features for prediction
        
        Returns:
        tuple: (long_prob, short_prob, metadata_dict)
        """
        start_time = time.time()
        metadata = {
            'model_used': 'hybrid',
            'rf_confidence': 0,
            'lstm_confidence': 0,
            'features_used': list(features.columns) if not features.empty else [],
            'error': None
        }
        
        # Default probabilities (neutral position)
        final_prob_long, final_prob_short = 0.5, 0.5
        
        try:
            if not self.model_loaded:
                raise ValueError("Model not properly loaded")
            
            if features.empty:
                raise ValueError("Empty features DataFrame")
            
            # Step 1: Scale the incoming features
            scaled_features = self.scaler.transform(features)
            
            # Step 2: Get predictions from Random Forest
            rf_proba = self.rf_model.predict_proba(scaled_features)
            rf_long_prob = rf_proba[0][1] if len(rf_proba[0]) > 1 else 0.5
            rf_short_prob = rf_proba[0][0] if len(rf_proba[0]) > 0 else 0.5
            
            metadata['rf_confidence'] = float(np.max(rf_proba[0]))
            
            # Step 3: Get predictions from LSTM if available
            lstm_long_prob, lstm_short_prob = 0.5, 0.5
            
            if self.lstm_model is not None:
                # Reshape data for the LSTM model
                lstm_input = scaled_features.reshape(scaled_features.shape[0], scaled_features.shape[1], 1)
                lstm_proba = self.lstm_model.predict(lstm_input, verbose=0)[0]
                
                lstm_long_prob = lstm_proba[1] if len(lstm_proba) > 1 else 0.5
                lstm_short_prob = lstm_proba[0] if len(lstm_proba) > 0 else 0.5
                metadata['lstm_confidence'] = float(np.max(lstm_proba))
                metadata['model_used'] = 'hybrid'
            else:
                metadata['model_used'] = 'rf_only'
            
            # Step 4: Combine predictions
            if self.lstm_model is not None:
                # Weighted average (can adjust weights based on model confidence)
                rf_weight = 0.6
                lstm_weight = 0.4
                
                final_prob_long = (rf_weight * rf_long_prob + lstm_weight * lstm_long_prob)
                final_prob_short = (rf_weight * rf_short_prob + lstm_weight * lstm_short_prob)
            else:
                # Use only Random Forest
                final_prob_long = rf_long_prob
                final_prob_short = rf_short_prob
            
            # Ensure probabilities are valid
            final_prob_long = max(0, min(1, final_prob_long))
            final_prob_short = max(0, min(1, final_prob_short))
            
            # Normalize to sum to 1 (if needed)
            total = final_prob_long + final_prob_short
            if total > 1:
                final_prob_long /= total
                final_prob_short /= total
            
            # Update prediction metrics
            self.prediction_latency = (time.time() - start_time) * 1000  # ms
            self.prediction_count += 1
            self.last_prediction_time = datetime.now()
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            metadata['error'] = str(e)
            # Fallback to neutral position on error
        
        metadata['latency_ms'] = self.prediction_latency
        metadata['timestamp'] = datetime.now().isoformat()
        
        return final_prob_long, final_prob_short, metadata
    
    def predict_batch(self, features_batch: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Predict on a batch of data for better performance"""
        start_time = time.time()
        metadata = {
            'batch_size': len(features_batch),
            'model_used': 'hybrid',
            'errors': []
        }
        
        long_probs = np.full(len(features_batch), 0.5)
        short_probs = np.full(len(features_batch), 0.5)
        
        try:
            if not self.model_loaded:
                raise ValueError("Model not properly loaded")
            
            if features_batch.empty:
                raise ValueError("Empty features batch")
            
            # Scale features
            scaled_features = self.scaler.transform(features_batch)
            
            # RF predictions
            rf_probas = self.rf_model.predict_proba(scaled_features)
            rf_long_probs = rf_probas[:, 1] if rf_probas.shape[1] > 1 else np.full(len(features_batch), 0.5)
            rf_short_probs = rf_probas[:, 0] if rf_probas.shape[0] > 0 else np.full(len(features_batch), 0.5)
            
            # LSTM predictions if available
            if self.lstm_model is not None:
                lstm_input = scaled_features.reshape(scaled_features.shape[0], scaled_features.shape[1], 1)
                lstm_probas = self.lstm_model.predict(lstm_input, verbose=0)
                lstm_long_probs = lstm_probas[:, 1] if lstm_probas.shape[1] > 1 else np.full(len(features_batch), 0.5)
                lstm_short_probs = lstm_probas[:, 0] if lstm_probas.shape[0] > 0 else np.full(len(features_batch), 0.5)
                
                # Combine predictions
                rf_weight = 0.6
                lstm_weight = 0.4
                
                long_probs = (rf_weight * rf_long_probs + lstm_weight * lstm_long_probs)
                short_probs = (rf_weight * rf_short_probs + lstm_weight * lstm_short_probs)
            else:
                long_probs = rf_long_probs
                short_probs = rf_short_probs
                metadata['model_used'] = 'rf_only'
            
            # Ensure valid probabilities
            long_probs = np.clip(long_probs, 0, 1)
            short_probs = np.clip(short_probs, 0, 1)
            
            # Update metrics
            self.prediction_latency = (time.time() - start_time) * 1000 / len(features_batch)  # avg ms per prediction
            self.prediction_count += len(features_batch)
            self.last_prediction_time = datetime.now()
            
        except Exception as e:
            logger.error(f"Batch prediction error: {e}")
            metadata['errors'].append(str(e))
        
        metadata['latency_ms'] = self.prediction_latency
        metadata['timestamp'] = datetime.now().isoformat()
        
        return long_probs, short_probs, metadata
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        info = {
            'model_loaded': self.model_loaded,
            'rf_model_loaded': self.rf_model is not None,
            'lstm_model_loaded': self.lstm_model is not None,
            'scaler_loaded': self.scaler is not None,
            'feature_count': len(self.feature_names),
            'prediction_count': self.prediction_count,
            'avg_latency_ms': self.prediction_latency,
            'last_prediction_time': self.last_prediction_time.isoformat() if self.last_prediction_time else None,
            'tensorflow_available': TENSORFLOW_AVAILABLE,
            'ta_available': TA_AVAILABLE
        }
        
        if self.rf_model:
            info['rf_model_type'] = type(self.rf_model).__name__
            if hasattr(self.rf_model, 'n_estimators'):
                info['rf_estimators'] = self.rf_model.n_estimators
        
        return info
    
    def save_model(self, path: str) -> bool:
        """Save the current model state"""
        try:
            model_data = {
                'config': self.config,
                'feature_names': self.feature_names,
                'prediction_count': self.prediction_count
            }
            
            with open(Path(path) / 'model_info.json', 'w') as f:
                json.dump(model_data, f, indent=2)
            
            logger.info(f"Model info saved to {path}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving model info: {e}")
            return False

# Fallback model for when primary model fails
class FallbackModel:
    """Simple fallback model that uses basic technical indicators"""
    def __init__(self):
        self.model_loaded = True
        logger.info("Fallback model initialized")
    
    def process_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create simple features for fallback prediction"""
        processed_df = df.copy()
        
        # Basic features
        if 'close' in processed_df.columns:
            processed_df['returns'] = processed_df['close'].pct_change()
            processed_df['ma_20'] = processed_df['close'].rolling(20).mean()
            processed_df['ma_50'] = processed_df['close'].rolling(50).mean()
            processed_df['price_vs_ma20'] = processed_df['close'] / processed_df['ma_20'] - 1
            processed_df['price_vs_ma50'] = processed_df['close'] / processed_df['ma_50'] - 1
        
        if 'volume' in processed_df.columns:
            processed_df['volume_ma20'] = processed_df['volume'].rolling(20).mean()
            processed_df['volume_ratio'] = processed_df['volume'] / processed_df['volume_ma20'].replace(0, 1)
        
        return processed_df.fillna(0)
    
    def predict(self, features: pd.DataFrame) -> Tuple[float, float, Dict[str, Any]]:
        """Simple trend-following fallback strategy"""
        metadata = {
            'model_used': 'fallback',
            'strategy': 'trend_following'
        }
        
        # Default to neutral
        long_prob, short_prob = 0.5, 0.5
        
        try:
            if not features.empty and 'price_vs_ma20' in features.columns:
                # Simple trend following logic
                last_row = features.iloc[-1] if len(features) > 0 else features.iloc[0]
                trend_strength = last_row.get('price_vs_ma20', 0)
                
                if trend_strength > 0.02:  # 2% above MA
                    long_prob, short_prob = 0.7, 0.3
                elif trend_strength < -0.02:  # 2% below MA
                    long_prob, short_prob = 0.3, 0.7
                # else remain neutral
                
            metadata['trend_strength'] = trend_strength if 'trend_strength' in locals() else 0
            
        except Exception as e:
            logger.error(f"Fallback model error: {e}")
            metadata['error'] = str(e)
        
        return long_prob, short_prob, metadata

# Model factory function
def create_model(config: Dict[str, Any], fallback: bool = True):
    """
    Create a model instance with fallback support
    
    Parameters:
    config: Model configuration dictionary
    fallback: Whether to enable fallback model
    
    Returns:
    HybridModel or FallbackModel instance
    """
    try:
        model = HybridModel(config)
        if model.model_loaded:
            return model
        elif fallback:
            logger.warning("Primary model failed, using fallback")
            return FallbackModel()
        else:
            raise ValueError("Model initialization failed and fallback disabled")
    except Exception as e:
        logger.error(f"Error creating model: {e}")
        if fallback:
            return FallbackModel()
        else:
            raise

# Utility function for time import (added at the end to avoid circular import issues)
import time