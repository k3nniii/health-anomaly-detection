"""
Universal Healthcare Anomaly Detection System (UHADS) API
=========================================================

A Flask-based backend engine designed for real-time cybersecurity monitoring 
of Medical Internet of Things (MIoT) devices. This system simulates network 
traffic analysis using the WUSTL-EHMS-2020 dataset to detect cyberattacks.

Key Features:
- Multi-Model Architecture: Toggles between Random Forest, XGBoost, and CNN-LSTM models.
- Custom Preprocessing: Implements specialized Scikit-Learn transformers for hybrid data.
- Real-Time Simulation: Background threading engine for continuous batch processing.
- RESTful API: Endpoints for live metrics, threat alerts, and system health status.
"""

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
import numpy as np
import pandas as pd
import time
import os
import json
from datetime import datetime, timedelta
import threading
from collections import deque, Counter
import logging
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder, OneHotEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
import tensorflow as tf
import joblib

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('anomaly_detection.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app, resources={
    r"/api/*": {
        "origins": ["http://localhost:3000", "http://localhost:5173"],
        "methods": ["GET", "POST", "OPTIONS", "PUT", "DELETE"],
        "allow_headers": ["Content-Type", "Authorization"]
    }
})

# ============================================================================
# CUSTOM PREPROCESSING CLASSES
# ============================================================================

@tf.keras.utils.register_keras_serializable()
def sum_over_time(xin):
    return tf.reduce_sum(xin, axis=1)

try:
    from category_encoders import TargetEncoder
except ImportError:
    class TargetEncoder(BaseEstimator, TransformerMixin):
        def __init__(self, handle_unknown='value', handle_missing='value'):
            self.handle_unknown = handle_unknown
            self.handle_missing = handle_missing
            self.encoding_dict_ = {}
            self.global_mean_ = 0
        def fit(self, X, y): return self
        def transform(self, X):
            X_series = pd.Series(X) if not isinstance(X, pd.Series) else X
            return X_series.map(self.encoding_dict_).fillna(self.global_mean_)


class UniversalMissingValueHandler(BaseEstimator, TransformerMixin):
    def __init__(self, numerical_strategy='median', categorical_strategy='mode'):
        self.numerical_strategy = numerical_strategy
        self.categorical_strategy = categorical_strategy
        self.fill_values_ = {}
        self.column_types_ = {}

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        for col in X_df.columns:
            if pd.api.types.is_numeric_dtype(X_df[col]):
                self.column_types_[col] = 'numerical'
                if self.numerical_strategy == 'median':
                    self.fill_values_[col] = X_df[col].median()
                elif self.numerical_strategy == 'mean':
                    self.fill_values_[col] = X_df[col].mean()
                else:
                    self.fill_values_[col] = 0
            else:
                self.column_types_[col] = 'categorical'
                if self.categorical_strategy == 'mode':
                    mode_val = X_df[col].mode()
                    self.fill_values_[col] = mode_val[0] if not mode_val.empty else 'missing'
                else:
                    self.fill_values_[col] = 'missing'
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        for col in X_df.columns:
            if col in self.fill_values_:
                X_df[col] = X_df[col].fillna(self.fill_values_[col])
        return X_df


class SmartCategoricalEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, encoding_strategy=None, handle_unknown='value'):
        self.encoding_strategy = encoding_strategy or {}
        self.handle_unknown = handle_unknown
        self.encoders_ = {}
        self.encoded_columns_ = []
        self.original_columns_ = []
        
    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        self.original_columns_ = list(X_df.columns)
        for col in X_df.columns:
            if col not in self.encoding_strategy:
                continue
            strategy = self.encoding_strategy[col]
            if strategy == 'label':
                encoder = LabelEncoder()
                encoder.fit(X_df[col].astype(str))
                self.encoders_[col] = encoder
            elif strategy == 'onehot':
                encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='if_binary')
                encoder.fit(X_df[[col]].astype(str))
                self.encoders_[col] = encoder
            elif strategy == 'target' and y is not None:
                encoder = TargetEncoder(handle_unknown='value', handle_missing='value')
                encoder.fit(X_df[col].astype(str), y)
                self.encoders_[col] = encoder
        return self
    
    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        result_dfs = []
        for col in self.original_columns_:
            if col in self.encoders_:
                encoder = self.encoders_[col]
                if isinstance(encoder, LabelEncoder):
                    try:
                        encoded = encoder.transform(X_df[col].astype(str))
                    except ValueError:
                        encoded = pd.Series(X_df[col].astype(str)).map(
                            lambda x: encoder.transform([x])[0] if x in encoder.classes_ else -1
                        ).values
                    result_dfs.append(pd.DataFrame({col: encoded}, index=X_df.index))
                elif isinstance(encoder, OneHotEncoder):
                    encoded = encoder.transform(X_df[[col]].astype(str))
                    feature_names = [f"{col}_{cat}" for cat in encoder.get_feature_names_out([col])]
                    result_dfs.append(pd.DataFrame(encoded, columns=feature_names, index=X_df.index))
                elif isinstance(encoder, TargetEncoder):
                    encoded = encoder.transform(X_df[col].astype(str))
                    if hasattr(encoded, 'values'):
                        encoded_values = encoded.values
                    else:
                        encoded_values = encoded
                    if isinstance(encoded_values, np.ndarray) and encoded_values.ndim == 2:
                        encoded_values = encoded_values.ravel()
                    result_dfs.append(pd.DataFrame({col: encoded_values}, index=X_df.index))
            else:
                result_dfs.append(X_df[[col]])
        if not result_dfs:
            return pd.DataFrame(index=X_df.index)
        result = pd.concat(result_dfs, axis=1)
        self.encoded_columns_ = list(result.columns)
        return result


class UniversalOutlierHandler(BaseEstimator, TransformerMixin):
    def __init__(self, iqr_multiplier=3.0):
        self.iqr_multiplier = iqr_multiplier
        self.bounds_ = {}

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        for col in X_df.columns:
            if pd.api.types.is_numeric_dtype(X_df[col]):
                Q1 = X_df[col].quantile(0.25)
                Q3 = X_df[col].quantile(0.75)
                IQR = Q3 - Q1
                self.bounds_[col] = (Q1 - self.iqr_multiplier * IQR, Q3 + self.iqr_multiplier * IQR)
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        for col, (lower, upper) in self.bounds_.items():
            if col in X_df.columns and pd.api.types.is_numeric_dtype(X_df[col]):
                X_df[col] = X_df[col].clip(lower=lower, upper=upper)
        return X_df


class UniversalFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, feature_types=None):
        self.feature_types = feature_types or {}
        self.created_features_ = []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        X_new = X_df.copy()
        numeric_cols = [col for col in X_df.columns if pd.api.types.is_numeric_dtype(X_df[col])]
        if len(numeric_cols) >= 2:
            for i, col1 in enumerate(numeric_cols[:5]):
                for col2 in numeric_cols[i+1:6]:
                    X_new[f'{col1}_x_{col2}'] = X_df[col1] * X_df[col2]
                    X_new[f'{col1}_div_{col2}'] = X_df[col1] / (X_df[col2].replace(0, 1e-6) + 1e-6)
        if len(numeric_cols) >= 3:
            X_new['num_mean'] = X_df[numeric_cols].mean(axis=1)
            X_new['num_std'] = X_df[numeric_cols].std(axis=1)
            X_new['num_max'] = X_df[numeric_cols].max(axis=1)
            X_new['num_min'] = X_df[numeric_cols].min(axis=1)
        cat_cols = [col for col in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[col])]
        if len(cat_cols) >= 2:
            for i, col1 in enumerate(cat_cols[:3]):
                for col2 in cat_cols[i+1:4]:
                    X_new[f'{col1}_and_{col2}'] = X_df[col1].astype(str) + '_' + X_df[col2].astype(str)
        X_new.fillna(0, inplace=True)
        self.created_features_ = [col for col in X_new.columns if col not in X_df.columns]
        return X_new


# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_DIR = './models'
DATASET_PATH = './data/wustl-ehms-2020_with_attacks_categories.csv'
BATCH_SIZE = 20
PROCESSING_INTERVAL = 1.5

ATTACK_TYPES = {}
DEVICE_TYPES = ['Cardiac Monitor', 'Infusion Pump', 'Blood Pressure Monitor', 
                'Ventilator', 'MRI Scanner', 'Insulin Pump', 'Patient Monitor']


# ============================================================================
# GLOBAL STATE
# ============================================================================

class SystemState:
    def __init__(self):
        self.models_loaded = False
        self.dataset_loaded = False
        self.processing_active = False
        
        self.rf_model = None
        self.xgb_model = None
        self.cnn_lstm_model = None
        self.preprocessor = None
        self.label_encoder = None
        self.feature_types = None
        
        # *** FIX: Track normal class index ***
        self.normal_class_idx = None
        self.normal_class_label = None
        
        self.dataset = None
        self.dataset_features = None
        self.current_index = 0
        self.current_model = 'xgboost'
        
        self.recent_alerts = deque(maxlen=100)
        self.attack_distribution = Counter()
        self.hourly_stats = deque(maxlen=24)
        self.model_performance = {}
        
        self.traffic_stats = {
            'packetsPerSec': 0,
            'bytesPerSec': 0,
            'activeDevices': len(DEVICE_TYPES),
            'threatLevel': 'low',
            'totalProcessed': 0,
            'anomalyRate': 0.0,
            'normalCount': 0,  # *** Track normal traffic ***
            'attackCount': 0   # *** Track attack traffic ***
        }
        
        self.processing_times = deque(maxlen=100)
        self.prediction_history = deque(maxlen=1000)

state = SystemState()


# ============================================================================
# HELPER FUNCTION: Check if prediction is anomaly
# ============================================================================

def is_anomaly(prediction):
    """
    Check if a prediction is an anomaly (attack) vs normal traffic.
    Uses the correct normal_class_idx instead of assuming class 0.
    """
    if state.normal_class_idx is not None:
        return prediction != state.normal_class_idx
    else:
        # Fallback: try to find normal class by name
        if state.label_encoder is not None:
            for idx, label in enumerate(state.label_encoder.classes_):
                if str(label).lower().strip() in ['normal', 'benign', 'legitimate']:
                    return prediction != idx
        # Last resort fallback
        return prediction != 0


def get_attack_type_name(prediction):
    """Get the attack type name, handling normal class specially"""
    label = ATTACK_TYPES.get(prediction, 'Unknown')
    if prediction == state.normal_class_idx:
        return 'Normal'
    return label


# ============================================================================
# MODEL AND DATA LOADING
# ============================================================================

def load_models():
    """Load all models and preprocessing pipeline"""
    global ATTACK_TYPES
    
    if not os.path.exists(MODEL_DIR):
        logger.error(f"Model directory not found: {MODEL_DIR}")
        return False
    
    try:
        logger.info("Loading models and preprocessors...")
        tf.keras.config.enable_unsafe_deserialization()
        
        # 1. Load Preprocessors
        try:
            preprocessor_path = os.path.join(MODEL_DIR, 'universal_preprocessor.pkl')
            if not os.path.exists(preprocessor_path):
                preprocessor_path = os.path.join(MODEL_DIR, 'preprocessor.pkl')
            state.preprocessor = joblib.load(preprocessor_path)
            state.label_encoder = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))
        except Exception as e:
            logger.critical(f"Failed to load preprocessors: {e}")
            return False

        # Load anomaly config to get normal_class_idx
        anomaly_config_path = os.path.join(MODEL_DIR, 'anomaly_config.pkl')
        if os.path.exists(anomaly_config_path):
            anomaly_config = joblib.load(anomaly_config_path)
            state.normal_class_idx = anomaly_config.get('normal_class_idx')
            if state.normal_class_idx is not None:
                state.normal_class_label = state.label_encoder.classes_[state.normal_class_idx]
                logger.info(f"✓ Normal class loaded: index={state.normal_class_idx}, label='{state.normal_class_label}'")
        else:
            # Try to auto-detect normal class from label encoder
            logger.warning("anomaly_config.pkl not found, attempting to auto-detect normal class...")
            for idx, label in enumerate(state.label_encoder.classes_):
                if str(label).lower().strip() in ['normal', 'benign', 'legitimate', 'clean']:
                    state.normal_class_idx = idx
                    state.normal_class_label = label
                    logger.info(f"✓ Auto-detected normal class: index={idx}, label='{label}'")
                    break
            
            if state.normal_class_idx is None:
                logger.warning("⚠ Could not detect normal class! All predictions will be treated as anomalies.")

        # 2. Load Random Forest
        try:
            state.rf_model = joblib.load(os.path.join(MODEL_DIR, 'random_forest_model.pkl'))
            logger.info("✓ Random Forest loaded")
        except Exception as e:
            logger.error(f"Failed to load Random Forest: {e}")

        # 3. Load XGBoost
        try:
            state.xgb_model = joblib.load(os.path.join(MODEL_DIR, 'xgboost_model.pkl'))
            logger.info("✓ XGBoost loaded")
        except Exception as e:
            logger.error(f"Failed to load XGBoost: {e}")

        # 4. Load CNN-LSTM
        try:
            state.cnn_lstm_model = tf.keras.models.load_model(
                os.path.join(MODEL_DIR, 'cnn_lstm_model.h5'), 
                safe_mode=False,
                compile=False 
            )
            logger.info("✓ CNN-LSTM loaded")
        except Exception as e:
            logger.error(f"Failed to load CNN-LSTM model: {e}")
            state.cnn_lstm_model = None

        # Load feature types
        feature_types_path = os.path.join(MODEL_DIR, 'feature_types.pkl')
        if os.path.exists(feature_types_path):
            state.feature_types = joblib.load(feature_types_path)
        
        # Build attack types mapping
        ATTACK_TYPES = {i: label for i, label in enumerate(state.label_encoder.classes_)}
        
        # Log which class is normal vs attack
        logger.info("Class mapping:")
        for idx, label in ATTACK_TYPES.items():
            class_type = "NORMAL" if idx == state.normal_class_idx else "ATTACK"
            logger.info(f"   {idx}: {label} ({class_type})")
        
        state.model_performance = {
            'randomforest': {'predictions': 0, 'avg_time': 0, 'accuracy': 0, 'attack_f1': 0},
            'xgboost': {'predictions': 0, 'avg_time': 0, 'accuracy': 0, 'attack_f1': 0},
            'cnnlstm': {'predictions': 0, 'avg_time': 0, 'accuracy': 0, 'attack_f1': 0}
        }
        
        state.models_loaded = True
        logger.info("✓ Models loaded successfully")
        
        return True
        
    except Exception as e:
        logger.error(f"General model loading error: {e}", exc_info=True)
        return False


def load_dataset():
    """Load and prepare dataset for processing"""
    
    if not state.models_loaded:
        if not load_models():
            return False
    
    try:
        if not os.path.exists(DATASET_PATH):
            logger.error(f"Dataset not found: {DATASET_PATH}")
            return False
        
        logger.info(f"Loading dataset from {DATASET_PATH}")
        full_df = pd.read_csv(DATASET_PATH, low_memory=False)
        logger.info(f"✓ Raw dataset loaded: {len(full_df)} records")
        
        if 'label' in full_df.columns:
            target_col = 'label'
        elif 'Label' in full_df.columns:
            target_col = 'Label'
        else:
            logger.error("No target column found in dataset")
            return False
        
        state.dataset = full_df.drop(columns=[target_col])
        state.dataset_features = list(state.dataset.columns)
        state.true_labels = state.label_encoder.transform(full_df[target_col])
        
        # Log normal vs attack distribution in dataset
        if state.normal_class_idx is not None:
            normal_count = np.sum(state.true_labels == state.normal_class_idx)
            attack_count = np.sum(state.true_labels != state.normal_class_idx)
            logger.info(f"✓ Dataset distribution:")
            logger.info(f"   Normal traffic: {normal_count:,} ({normal_count/len(state.true_labels)*100:.1f}%)")
            logger.info(f"   Attack traffic: {attack_count:,} ({attack_count/len(state.true_labels)*100:.1f}%)")
        
        state.current_index = 0
        state.dataset_loaded = True
        
        return True
        
    except Exception as e:
        logger.error(f"Dataset loading error: {e}", exc_info=True)
        return False


# ============================================================================
# REAL-TIME PROCESSING ENGINE
# ============================================================================

def process_next_batch(model_type='xgboost', batch_size=BATCH_SIZE):
    """Process next batch with proper anomaly detection"""
    
    if state.dataset is None or not state.models_loaded:
        return None
    
    end_index = min(state.current_index + batch_size, len(state.dataset))
    
    if state.current_index >= len(state.dataset):
        state.current_index = 0
        end_index = batch_size
    
    batch = state.dataset.iloc[state.current_index:end_index]
    true_labels_batch = state.true_labels[state.current_index:end_index]
    state.current_index = end_index
    
    if len(batch) == 0:
        return None
    
    try:
        start_time = time.time()
        
        features_processed = state.preprocessor.transform(batch)
        
        if model_type == 'randomforest':
            if state.rf_model is None: raise Exception("Random Forest not loaded")
            predictions = state.rf_model.predict(features_processed)
            confidences = state.rf_model.predict_proba(features_processed).max(axis=1)
            model_key = 'randomforest'
        elif model_type == 'xgboost':
            if state.xgb_model is None: raise Exception("XGBoost not loaded")
            predictions = state.xgb_model.predict(features_processed)
            confidences = state.xgb_model.predict_proba(features_processed).max(axis=1)
            model_key = 'xgboost'
        else:
            if state.cnn_lstm_model is None:
                return None 
            pred_proba = state.cnn_lstm_model.predict(features_processed, verbose=0)
            predictions = np.argmax(pred_proba, axis=1)
            confidences = pred_proba.max(axis=1)
            model_key = 'cnnlstm'
        
        batch_accuracy = np.mean(predictions == true_labels_batch)
        processing_time = (time.time() - start_time) * 1000
        state.processing_times.append(processing_time)
        
        # Update model performance
        state.model_performance[model_key]['predictions'] += len(predictions)
        state.model_performance[model_key]['avg_time'] = np.mean(list(state.processing_times))
        
        alpha = 0.1 
        current_accuracy = state.model_performance[model_key].get('accuracy', 0)
        if current_accuracy == 0:
            state.model_performance[model_key]['accuracy'] = batch_accuracy
        else:
            state.model_performance[model_key]['accuracy'] = (1 - alpha) * current_accuracy + alpha * batch_accuracy
        
        # Calculate attack-specific metrics
        if state.normal_class_idx is not None:
            true_is_attack = true_labels_batch != state.normal_class_idx
            pred_is_attack = predictions != state.normal_class_idx
            
            # Attack detection metrics
            tp = np.sum(true_is_attack & pred_is_attack)
            fp = np.sum(~true_is_attack & pred_is_attack)
            fn = np.sum(true_is_attack & ~pred_is_attack)
            
            attack_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            attack_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            attack_f1 = 2 * attack_precision * attack_recall / (attack_precision + attack_recall) if (attack_precision + attack_recall) > 0 else 0
            
            state.model_performance[model_key]['precision'] = attack_precision
            state.model_performance[model_key]['recall'] = attack_recall
            state.model_performance[model_key]['f1_score'] = attack_f1
            state.model_performance[model_key]['attack_f1'] = attack_f1
        else:
            state.model_performance[model_key]['precision'] = batch_accuracy
            state.model_performance[model_key]['recall'] = batch_accuracy 
            state.model_performance[model_key]['f1_score'] = batch_accuracy
        
        # Process results
        anomalies_detected = 0
        normal_detected = 0
        
        for i, (pred, conf, true_label) in enumerate(zip(predictions, confidences, true_labels_batch)):
            sample_row = batch.iloc[i]
            
            attack_type = get_attack_type_name(pred)
            
            # Use proper is_anomaly check
            pred_is_anomaly = is_anomaly(pred)
            
            state.prediction_history.append({
                'timestamp': time.time(),
                'predicted': int(pred),
                'actual': int(true_label),
                'confidence': float(conf),
                'correct': bool(pred == true_label),
                'is_anomaly': pred_is_anomaly
            })
            
            # Only count actual attacks in distribution
            if pred_is_anomaly:
                state.attack_distribution[attack_type] += 1
                anomalies_detected += 1
            else:
                normal_detected += 1
            
            # Generate alert for high-confidence anomalies
            if pred_is_anomaly and conf > 0.7:
                alert = create_alert(pred, conf, attack_type, sample_row)
                state.recent_alerts.appendleft(alert)
        
        update_traffic_stats(batch, predictions)
        update_hourly_stats(predictions, confidences)
        
        state.traffic_stats['totalProcessed'] += len(batch)
        state.traffic_stats['normalCount'] += normal_detected
        state.traffic_stats['attackCount'] += anomalies_detected
        state.traffic_stats['anomalyRate'] = anomalies_detected / len(batch) if len(batch) > 0 else 0
        
        return {
            'processed': len(batch),
            'anomalies': anomalies_detected,
            'normal': normal_detected,
            'avgConfidence': float(confidences.mean()),
            'processingTime': processing_time,
            'accuracy': batch_accuracy
        }
        
    except Exception as e:
        logger.error(f"Batch processing error: {e}", exc_info=True)
        return None


def create_alert(prediction, confidence, attack_type, sample):
    """Create detailed alert object"""
    severity = 'critical' if confidence > 0.95 else 'high' if confidence > 0.85 else 'medium'
    
    source_ip = f"192.168.{np.random.randint(1, 255)}.{np.random.randint(1, 255)}"
    dest_ip = f"10.0.{np.random.randint(1, 255)}.{np.random.randint(1, 255)}"
    
    if 'source_ip' in sample.index:
        source_ip = sample['source_ip']
    if 'destination_ip' in sample.index:
        dest_ip = sample['destination_ip']
    
    return {
        'id': int(time.time() * 1000000) + np.random.randint(0, 1000),
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'attackType': attack_type,
        'device': np.random.choice(DEVICE_TYPES),
        'confidence': float(confidence),
        'severity': severity,
        'sourceIP': str(source_ip),
        'destinationIP': str(dest_ip),
        'description': f"Detected {attack_type} with {confidence*100:.1f}% confidence",
        'status': 'active'
    }


def update_traffic_stats(batch, predictions):
    """Update real-time traffic statistics"""
    packets = 0
    bytes_total = 0
    
    if 'total_fwd_packets' in batch.columns:
        packets = batch['total_fwd_packets'].sum()
    if 'total_length_fwd_packets' in batch.columns:
        bytes_total = batch['total_length_fwd_packets'].sum()
    
    state.traffic_stats['packetsPerSec'] = int(packets / len(batch)) if len(batch) > 0 else 0
    state.traffic_stats['bytesPerSec'] = int(bytes_total / len(batch)) if len(batch) > 0 else 0
    
    # Use proper is_anomaly check for threat level
    anomaly_mask = np.array([is_anomaly(p) for p in predictions])
    anomaly_ratio = anomaly_mask.sum() / len(predictions) if len(predictions) > 0 else 0
    
    if anomaly_ratio > 0.6:
        state.traffic_stats['threatLevel'] = 'critical'
    elif anomaly_ratio > 0.4:
        state.traffic_stats['threatLevel'] = 'high'
    elif anomaly_ratio > 0.2:
        state.traffic_stats['threatLevel'] = 'medium'
    else:
        state.traffic_stats['threatLevel'] = 'low'


def update_hourly_stats(predictions, confidences):
    """Track hourly statistics"""
    current_hour = datetime.now().strftime('%H:00')
    
    # Use proper is_anomaly check
    anomaly_mask = np.array([is_anomaly(p) for p in predictions])
    
    stats = {
        'hour': current_hour,
        'total': len(predictions),
        'anomalies': int(anomaly_mask.sum()),
        'normal': int((~anomaly_mask).sum()),
        'avgConfidence': float(confidences.mean()),
        'timestamp': time.time()
    }
    
    state.hourly_stats = deque(
        [s for s in state.hourly_stats if time.time() - s['timestamp'] < 86400],
        maxlen=24
    )
    state.hourly_stats.append(stats)


def background_processor():
    """Background processing thread"""
    logger.info("Background processor started")
    
    while state.processing_active:
        try:
            result = process_next_batch(model_type=state.current_model, batch_size=BATCH_SIZE)
            if result:
                logger.debug(f"Processed batch: {result}")
            time.sleep(PROCESSING_INTERVAL)
        except Exception as e:
            logger.error(f"Background processing error: {e}", exc_info=True)
            time.sleep(5)
    
    logger.info("Background processor stopped")


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """System health check"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': state.models_loaded,
        'dataset_loaded': state.dataset_loaded,
        'processing_active': state.processing_active,
        'dataset_size': len(state.dataset) if state.dataset is not None else 0,
        'current_model': state.current_model,
        'available_models': ['randomforest', 'xgboost', 'cnnlstm'],
        'normal_class_idx': state.normal_class_idx,
        'normal_class_label': state.normal_class_label,
        'attack_types': len(ATTACK_TYPES),
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/current-model', methods=['GET'])
def get_current_model():
    return jsonify({
        'current_model': state.current_model,
        'processing_active': state.processing_active,
        'predictions_made': state.model_performance.get(state.current_model, {}).get('predictions', 0),
        'accuracy': state.model_performance.get(state.current_model, {}).get('accuracy', 0)
    })


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Get comprehensive model metrics for all models"""
    def prepare_metrics(metrics, name):
        return {
            'accuracy': metrics.get('accuracy', 0.0) * 100 if metrics.get('accuracy', 0) <= 1 else metrics.get('accuracy', 0),
            'precision': metrics.get('precision', 0.0) * 100 if metrics.get('precision', 0) <= 1 else metrics.get('precision', 0),
            'recall': metrics.get('recall', 0.0) * 100 if metrics.get('recall', 0) <= 1 else metrics.get('recall', 0),
            'f1_score': metrics.get('f1_score', 0.0) * 100 if metrics.get('f1_score', 0) <= 1 else metrics.get('f1_score', 0),
            'attack_f1': metrics.get('attack_f1', 0.0) * 100 if metrics.get('attack_f1', 0) <= 1 else metrics.get('attack_f1', 0),
            'processingTime': int(metrics.get('avg_time', 0)),
            'predictions': metrics.get('predictions', 0),
            'name': name
        }
    
    return jsonify({
        'randomforest': prepare_metrics(state.model_performance.get('randomforest', {}), 'Random Forest'),
        'xgboost': prepare_metrics(state.model_performance.get('xgboost', {}), 'XGBoost'),
        'cnnlstm': prepare_metrics(state.model_performance.get('cnnlstm', {}), 'CNN-LSTM')
    })


@app.route('/api/traffic-stats', methods=['GET'])
def get_traffic_stats():
    return jsonify({
        **state.traffic_stats,
        'avgProcessingTime': float(np.mean(list(state.processing_times))) if state.processing_times else 0,
        'normalClassLabel': state.normal_class_label
    })


@app.route('/api/alerts', methods=['GET'])
def get_alerts():
    limit = request.args.get('limit', 20, type=int)
    severity = request.args.get('severity', None)
    alerts = list(state.recent_alerts)[:limit]
    if severity:
        alerts = [a for a in alerts if a['severity'] == severity]
    return jsonify(alerts)


@app.route('/api/attack-distribution', methods=['GET'])
def get_attack_distribution():
    """Get attack type distribution (excludes normal traffic)"""
    return jsonify(dict(state.attack_distribution))


@app.route('/api/hourly-stats', methods=['GET'])
def get_hourly_stats():
    return jsonify(list(state.hourly_stats))


@app.route('/api/device-status', methods=['GET'])
def get_device_status():
    devices = []
    for device in DEVICE_TYPES:
        threats = sum(1 for alert in state.recent_alerts if alert['device'] == device)
        status = 'critical' if threats > 10 else 'warning' if threats > 3 else 'secure'
        devices.append({
            'name': device,
            'status': status,
            'count': np.random.randint(5, 20),
            'threats': threats,
            'lastSeen': datetime.now().isoformat()
        })
    return jsonify(devices)


@app.route('/api/start-processing', methods=['POST'])
def start_processing():
    if not state.models_loaded or not state.dataset_loaded:
        return jsonify({'error': 'Models or dataset not loaded'}), 400
    
    data = request.json or {}
    model = data.get('model', 'xgboost')
    
    model_mapping = {
        'randomforest': 'randomforest',
        'xgboost': 'xgboost',
        'cnnlstm': 'cnnlstm',
        'cnn-lstm': 'cnnlstm'
    }
    
    state.current_model = model_mapping.get(model.lower(), 'xgboost')
    
    if not state.processing_active:
        state.processing_active = True
        thread = threading.Thread(target=background_processor, daemon=True)
        thread.start()
        logger.info(f"Processing started with model: {state.current_model}")
    
    return jsonify({
        'status': 'started',
        'model': state.current_model,
        'batchSize': BATCH_SIZE,
        'normalClassIdx': state.normal_class_idx,
        'normalClassLabel': state.normal_class_label
    })


@app.route('/api/stop-processing', methods=['POST'])
def stop_processing():
    state.processing_active = False
    logger.info("Processing stopped")
    return jsonify({'status': 'stopped'})


@app.route('/api/predict', methods=['POST'])
def predict():
    if not state.models_loaded:
        return jsonify({'error': 'Models not loaded'}), 500
    
    try:
        data = request.json
        model_type = data.get('model', 'xgboost')
        
        if 'features' in data:
            features_df = pd.DataFrame([data['features']])
        elif 'data' in data:
            features_df = pd.DataFrame([data['data']])
        else:
            return jsonify({'error': 'No features provided'}), 400
        
        start_time = time.time()
        features_processed = state.preprocessor.transform(features_df)
        
        if model_type == 'randomforest':
            prediction = int(state.rf_model.predict(features_processed)[0])
            confidence = float(state.rf_model.predict_proba(features_processed)[0].max())
        elif model_type == 'xgboost':
            prediction = int(state.xgb_model.predict(features_processed)[0])
            confidence = float(state.xgb_model.predict_proba(features_processed)[0].max())
        else:
            pred_proba = state.cnn_lstm_model.predict(features_processed, verbose=0)
            prediction = int(np.argmax(pred_proba))
            confidence = float(pred_proba[0][prediction])
        
        processing_time = (time.time() - start_time) * 1000
        
        # Use proper is_anomaly check
        pred_is_anomaly = is_anomaly(prediction)
        
        return jsonify({
            'prediction': prediction,
            'attack_type': get_attack_type_name(prediction),
            'is_anomaly': pred_is_anomaly,
            'is_normal': not pred_is_anomaly,
            'confidence': confidence,
            'model': model_type,
            'processingTime': processing_time,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/model/switch', methods=['POST'])
def switch_model():
    data = request.json
    model = data.get('model', 'xgboost')
    
    model_mapping = {
        'randomforest': 'randomforest',
        'xgboost': 'xgboost',
        'cnnlstm': 'cnnlstm',
        'cnn-lstm': 'cnnlstm'
    }
    
    mapped_model = model_mapping.get(model.lower(), 'xgboost')
    
    if mapped_model not in ['randomforest', 'xgboost', 'cnnlstm']:
        return jsonify({'error': 'Invalid model name'}), 400
    
    old_model = state.current_model
    state.current_model = mapped_model
    state.prediction_history.clear()
    
    logger.info(f"Switched from {old_model} to {state.current_model}")
    
    return jsonify({
        'status': 'success',
        'previous_model': old_model,
        'current_model': state.current_model
    })


@app.route('/api/statistics/summary', methods=['GET'])
def get_statistics_summary():
    return jsonify({
        'totalProcessed': state.traffic_stats['totalProcessed'],
        'totalNormal': state.traffic_stats.get('normalCount', 0),
        'totalAnomalies': state.traffic_stats.get('attackCount', 0),
        'anomalyRate': state.traffic_stats['anomalyRate'],
        'attackDistribution': dict(state.attack_distribution.most_common(5)),
        'avgConfidence': float(np.mean([p['confidence'] for p in list(state.prediction_history)[-100:]])) if state.prediction_history else 0,
        'modelAccuracy': {k: v.get('accuracy', 0) for k, v in state.model_performance.items()},
        'attackF1': {k: v.get('attack_f1', 0) for k, v in state.model_performance.items()},
        'threatLevel': state.traffic_stats['threatLevel'],
        'activeAlerts': len([a for a in state.recent_alerts if a['status'] == 'active']),
        'normalClassLabel': state.normal_class_label
    })


# ============================================================================
# INITIALIZATION
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print("  UNIVERSAL HEALTHCARE ANOMALY DETECTION API (FIXED)")
    print("="*70)
    
    models_ok = load_models()
    dataset_ok = load_dataset()
    
    print(f"  Models: {'✓ Loaded' if models_ok else '✗ Not Loaded'}")
    print(f"  Dataset: {'✓ Loaded' if dataset_ok else '✗ Not Loaded'}")
    
    if models_ok:
        print(f"  Normal Class: {state.normal_class_idx} ('{state.normal_class_label}')")
        print(f"  Attack Types: {len(ATTACK_TYPES) - 1}")  # Minus normal
    
    if dataset_ok:
        print(f"  Dataset Size: {len(state.dataset):,} records")
    
    print(f"  Server: http://localhost:5000")
    print("="*70 + "\n")
    
    if models_ok and dataset_ok:
        state.processing_active = True
        thread = threading.Thread(target=background_processor, daemon=True)
        thread.start()
    
    app.run(debug=True, port=5000, host='0.0.0.0', use_reloader=False)