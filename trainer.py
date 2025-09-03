# enhanced_trainer.py
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress ALL warnings

print("🚀 Starting Enhanced Trainer")

# Only use guaranteed-to-work packages
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

def validate_data(df):
    """Validate data quality before processing"""
    if df.empty:
        raise ValueError("DataFrame is empty")
    
    required_columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    # Check for NaN values
    if df.isnull().values.any():
        print("⚠️ Warning: Data contains NaN values")
    
    return True

def create_advanced_features(df):
    """Create more sophisticated trading features"""
    df = df.copy()
    
    # Basic price features
    df['returns'] = df['close'].pct_change()
    df['volatility'] = df['returns'].rolling(window=20, min_periods=1).std()
    df['momentum'] = df['close'] / df['close'].shift(5) - 1
    
    # Volume features
    df['volume_ma'] = df['volume'].rolling(window=20, min_periods=1).mean()
    df['volume_ratio'] = df['volume'] / df['volume_ma']
    df['volume_oscillator'] = (df['volume'] - df['volume_ma']) / df['volume_ma']
    
    # Price momentum indicators
    df['sma_20'] = df['close'].rolling(window=20, min_periods=1).mean()
    df['sma_50'] = df['close'].rolling(window=50, min_periods=1).mean()
    df['price_vs_sma20'] = df['close'] / df['sma_20'] - 1
    df['sma_crossover'] = (df['sma_20'] > df['sma_50']).astype(int)
    
    # Volatility features
    df['atr'] = calculate_atr(df)  # Average True Range
    df['bb_upper'], df['bb_lower'] = calculate_bollinger_bands(df)
    df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
    
    # Support/Resistance-like features
    df['high_20'] = df['high'].rolling(window=20, min_periods=1).max()
    df['low_20'] = df['low'].rolling(window=20, min_periods=1).min()
    df['price_vs_high20'] = df['close'] / df['high_20'] - 1
    df['price_vs_low20'] = df['close'] / df['low_20'] - 1
    
    return df.dropna()

def calculate_atr(df, period=14):
    """Calculate Average True Range"""
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    
    true_range = np.maximum(high_low, np.maximum(high_close, low_close))
    return true_range.rolling(window=period, min_periods=1).mean()

def calculate_bollinger_bands(df, period=20, std_dev=2):
    """Calculate Bollinger Bands"""
    sma = df['close'].rolling(window=period, min_periods=1).mean()
    std = df['close'].rolling(window=period, min_periods=1).std()
    
    upper_band = sma + (std * std_dev)
    lower_band = sma - (std * std_dev)
    
    return upper_band, lower_band

def create_target_variable(df, future_periods=5, long_threshold=0.002, short_threshold=-0.002):
    """Create target variable with configurable parameters"""
    df = df.copy()
    
    # Calculate future returns
    df['future_return'] = df['close'].pct_change(periods=-future_periods).shift(-future_periods)
    
    # Create multi-class target
    df['target'] = 1  # HOLD (default)
    df.loc[df['future_return'] > long_threshold, 'target'] = 2  # LONG
    df.loc[df['future_return'] < short_threshold, 'target'] = 0  # SHORT
    
    # Check class distribution
    target_counts = df['target'].value_counts()
    print(f"📈 Target distribution:\n{target_counts}")
    
    return df['target'].dropna()

def run_training():
    print("📊 Loading data...")
    
    try:
        # Load data with error handling
        data_files = [f for f in os.listdir('data') if f.endswith('.csv')]
        if not data_files:
            raise FileNotFoundError("No CSV files found in data directory")
        
        all_data = pd.concat([pd.read_csv(f'data/{f}') for f in data_files])
        
        # Validate data
        validate_data(all_data)
        
        # Sort by timestamp if available
        if 'timestamp' in all_data.columns:
            all_data['timestamp'] = pd.to_datetime(all_data['timestamp'])
            all_data = all_data.sort_values('timestamp').reset_index(drop=True)
        
        # Create features
        print("🛠️ Creating features...")
        df = create_advanced_features(all_data)
        
        # Create target
        target = create_target_variable(df)
        features = df.loc[target.index].drop(columns=['future_return'], errors='ignore')
        
        # Select only numeric feature columns
        feature_columns = [col for col in features.columns if features[col].dtype in ['int64', 'float64']]
        features = features[feature_columns]
        
        print(f"✅ Using {len(feature_columns)} features: {feature_columns}")
        
        # Time-series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        accuracies = []
        
        print("🔁 Performing time-series cross-validation...")
        for train_index, test_index in tscv.split(features):
            X_train, X_test = features.iloc[train_index], features.iloc[test_index]
            y_train, y_test = target.iloc[train_index], target.iloc[test_index]
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train model
            model = RandomForestClassifier(
                n_estimators=100, 
                random_state=42, 
                max_depth=10,
                min_samples_split=5,
                class_weight='balanced'  # Handle class imbalance
            )
            model.fit(X_train_scaled, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            accuracies.append(accuracy)
        
        print(f"📊 Cross-validation accuracy: {np.mean(accuracies):.3f} (±{np.std(accuracies):.3f})")
        
        # Final training on all data
        print("🎯 Training final model on all data...")
        X_train, X_test, y_train, y_test = train_test_split(
            features, target, test_size=0.2, shuffle=False  # Don't shuffle time series data
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = RandomForestClassifier(
            n_estimators=100, 
            random_state=42, 
            max_depth=10,
            min_samples_split=5,
            class_weight='balanced'
        )
        model.fit(X_train_scaled, y_train)
        
        # Evaluate final model
        y_pred = model.predict(X_test_scaled)
        print("📋 Final Model Performance:")
        print(classification_report(y_test, y_pred))
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': features.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("🏆 Top 10 Feature Importances:")
        print(feature_importance.head(10))
        
        # Save model and artifacts
        os.makedirs('models', exist_ok=True)
        joblib.dump(model, 'models/rf_model.pkl')
        joblib.dump(scaler, 'models/scaler.pkl')
        feature_importance.to_csv('models/feature_importance.csv', index=False)
        
        # Save feature list for inference
        with open('models/feature_columns.txt', 'w') as f:
            f.write('\n'.join(features.columns))
        
        print("💾 Model and artifacts saved successfully!")
        
    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        raise

if __name__ == "__main__":
    run_training()