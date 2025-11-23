"""
Healthcare Network Anomaly Detection - UNIVERSAL Pipeline Implementation
Properly handles "normal" as non-anomaly class and applies SMOTE only to attack classes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                            f1_score, roc_auc_score, confusion_matrix,
                            classification_report, roc_curve, auc)
from sklearn.feature_selection import SelectKBest, mutual_info_classif, chi2
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
from xgboost import XGBClassifier
import lightgbm as lgb
from lightgbm import LGBMClassifier
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from scipy import stats
import time
import joblib
import warnings
from collections import Counter
import os

try:
    from category_encoders import TargetEncoder
    HAS_CATEGORY_ENCODERS = True
except ImportError:
    print("⚠ category_encoders not installed. Using fallback TargetEncoder.")
    HAS_CATEGORY_ENCODERS = False
    
    class TargetEncoder(BaseEstimator, TransformerMixin):
        def __init__(self, handle_unknown='value', handle_missing='value'):
            self.handle_unknown = handle_unknown
            self.handle_missing = handle_missing
            self.encoding_dict_ = {}
            self.global_mean_ = 0
            
        def fit(self, X, y):
            X_series = pd.Series(X) if not isinstance(X, pd.Series) else X
            y_series = pd.Series(y) if not isinstance(y, pd.Series) else y
            self.global_mean_ = y_series.mean()
            self.encoding_dict_ = y_series.groupby(X_series).mean().to_dict()
            return self
            
        def transform(self, X):
            X_series = pd.Series(X) if not isinstance(X, pd.Series) else X
            return X_series.map(self.encoding_dict_).fillna(self.global_mean_)

warnings.filterwarnings('ignore')

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

print("=" * 80)
print("UNIVERSAL HEALTHCARE NETWORK ANOMALY DETECTION SYSTEM")
print("=" * 80)


# ============================================================================
# CONFIGURATION - ANOMALY DETECTION SETTINGS
# ============================================================================

class AnomalyDetectionConfig:
    """Configuration for anomaly detection behavior"""
    
    # The label that represents NORMAL (non-anomaly) traffic
    NORMAL_LABEL = 'normal'
    
    # Alternative normal label patterns (case-insensitive matching)
    NORMAL_PATTERNS = ['normal', 'benign', 'legitimate', 'clean']
    
    # Classification mode: 'binary' or 'multiclass'
    # - 'binary': Normal vs Attack (all attacks grouped)
    # - 'multiclass': Normal + individual attack types
    CLASSIFICATION_MODE = 'multiclass'  # Change to 'binary' if needed
    
    # SMOTE settings
    APPLY_SMOTE_TO_NORMAL = False  # Never oversample normal class
    SMOTE_STRATEGY = 'minority_attacks'  # Only oversample attack classes
    
    @classmethod
    def identify_normal_label(cls, labels):
        """Automatically identify the normal/benign label in the dataset"""
        unique_labels = [str(l).lower().strip() for l in labels.unique()]
        
        for pattern in cls.NORMAL_PATTERNS:
            for label in unique_labels:
                if pattern in label:
                    # Return the original label (not lowercased)
                    for orig_label in labels.unique():
                        if str(orig_label).lower().strip() == label:
                            return orig_label
        return None


# ============================================================================
# 1. INTELLIGENT FEATURE TYPE DETECTION
# ============================================================================

class FeatureTypeAnalyzer:
    """Automatically detect feature types and suggest encoding strategies"""
    
    def __init__(self, cardinality_threshold=10):
        self.cardinality_threshold = cardinality_threshold
        self.feature_types = {}
        self.encoding_strategy = {}
        
    def analyze(self, df, target_col=None):
        print("\n[FEATURE TYPE ANALYSIS]")
        print("-" * 80)
        
        for col in df.columns:
            if col == target_col:
                continue
                
            n_unique = df[col].nunique()
            dtype = df[col].dtype
            
            if pd.api.types.is_numeric_dtype(df[col]):
                if n_unique <= self.cardinality_threshold:
                    self.feature_types[col] = 'categorical_numeric'
                    self.encoding_strategy[col] = 'label'
                else:
                    self.feature_types[col] = 'continuous'
                    self.encoding_strategy[col] = 'scale'
            else:
                if n_unique <= self.cardinality_threshold:
                    self.feature_types[col] = 'categorical_low'
                    self.encoding_strategy[col] = 'onehot'
                elif n_unique <= 50:
                    self.feature_types[col] = 'categorical_medium'
                    self.encoding_strategy[col] = 'target'
                else:
                    self.feature_types[col] = 'categorical_high'
                    self.encoding_strategy[col] = 'target'
        
        print(f"✓ Analyzed {len(self.feature_types)} features:")
        for ftype in ['continuous', 'categorical_low', 'categorical_medium', 
                      'categorical_high', 'categorical_numeric']:
            count = sum(1 for v in self.feature_types.values() if v == ftype)
            if count > 0:
                print(f"   - {ftype}: {count} features")
        
        return self.feature_types, self.encoding_strategy


# ============================================================================
# 2. UNIVERSAL CUSTOM TRANSFORMERS
# ============================================================================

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
                X_df[col].fillna(self.fill_values_[col], inplace=True)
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
                lower = Q1 - self.iqr_multiplier * IQR
                upper = Q3 + self.iqr_multiplier * IQR
                self.bounds_[col] = (lower, upper)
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
# 3. ENHANCED DATA LOADING WITH ANOMALY DETECTION AWARENESS
# ============================================================================

def load_and_prepare_data(filepath):
    """Load dataset with intelligent type detection and anomaly awareness"""
    print("\n[1] LOADING AND ANALYZING DATA")
    print("-" * 80)

    df = pd.read_csv(filepath, low_memory=False)
    print(f"✓ Dataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print(f"\n✓ Column types:\n{df.dtypes.value_counts()}")
    
    if 'label' in df.columns:
        print("\n" + "=" * 80)
        print("ANOMALY DETECTION ANALYSIS")
        print("=" * 80)
        
        # Identify normal label
        normal_label = AnomalyDetectionConfig.identify_normal_label(df['label'])
        
        if normal_label:
            print(f"\n✓ NORMAL (non-anomaly) label identified: '{normal_label}'")
        else:
            print(f"\n⚠ WARNING: Could not auto-detect normal label!")
            print(f"   Searched for patterns: {AnomalyDetectionConfig.NORMAL_PATTERNS}")
            print(f"   Available labels: {df['label'].unique()}")
            print(f"   Please set AnomalyDetectionConfig.NORMAL_LABEL manually")
        
        print("\n✓ Full class distribution:")
        class_dist = df['label'].value_counts()
        total = len(df)
        
        normal_count = 0
        attack_count = 0
        
        for label, count in class_dist.items():
            is_normal = str(label).lower().strip() == str(normal_label).lower().strip() if normal_label else False
            label_type = "← NORMAL (non-anomaly)" if is_normal else "← ATTACK (anomaly)"
            print(f"   {label}: {count:,} ({count/total*100:.2f}%) {label_type}")
            
            if is_normal:
                normal_count = count
            else:
                attack_count += count
        
        print(f"\n✓ Summary:")
        print(f"   Normal traffic:  {normal_count:,} ({normal_count/total*100:.2f}%)")
        print(f"   Attack traffic:  {attack_count:,} ({attack_count/total*100:.2f}%)")
        print(f"   Imbalance ratio: 1:{attack_count/normal_count:.2f}" if normal_count > 0 else "   N/A")
    
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"\n⚠ Missing values found: {missing.sum():,}")
    else:
        print("\n✓ No missing values found")
    
    return df


def initial_data_split(df, target_col='label', test_size=0.2, val_size=0.15, 
                       binary_mode=False):
    """Split data with stratification and optional binary conversion"""
    print("\n[2] SPLITTING DATA")
    print("-" * 80)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found!")

    X = df.drop(columns=[target_col])
    y = df[target_col].copy()
    
    # Identify normal label
    normal_label = AnomalyDetectionConfig.identify_normal_label(df[target_col])
    
    # OPTIONAL: Convert to binary classification
    if binary_mode or AnomalyDetectionConfig.CLASSIFICATION_MODE == 'binary':
        print("\n✓ Converting to BINARY classification (Normal vs Attack)")
        if normal_label:
            y = y.apply(lambda x: 0 if str(x).lower().strip() == str(normal_label).lower().strip() else 1)
            print(f"   0 = Normal ('{normal_label}')")
            print(f"   1 = Attack (all other classes)")
        else:
            raise ValueError("Cannot convert to binary mode: normal label not identified!")
    
    # Encode target
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Store normal class index for later use
    if normal_label and not binary_mode:
        try:
            normal_class_idx = list(label_encoder.classes_).index(normal_label)
            print(f"\n✓ Normal class encoded as index: {normal_class_idx}")
        except ValueError:
            normal_class_idx = None
    elif binary_mode:
        normal_class_idx = 0
        print(f"\n✓ Binary mode: Normal=0, Attack=1")
    else:
        normal_class_idx = None

    # Split
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=RANDOM_STATE, stratify=y_encoded
    )

    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_size_adjusted, 
        random_state=RANDOM_STATE, stratify=y_trainval
    )

    print(f"\n✓ Training set:   {X_train.shape[0]:,} samples ({len(X_train)/len(df)*100:.1f}%)")
    print(f"✓ Validation set: {X_val.shape[0]:,} samples ({len(X_val)/len(df)*100:.1f}%)")
    print(f"✓ Test set:       {X_test.shape[0]:,} samples ({len(X_test)/len(df)*100:.1f}%)")

    return X_train, X_val, X_test, y_train, y_val, y_test, label_encoder, normal_class_idx


# ============================================================================
# 4. UNIVERSAL PREPROCESSING PIPELINE
# ============================================================================

def create_universal_pipeline(X_train, y_train, feature_analyzer):
    print("\n[3] CREATING UNIVERSAL PREPROCESSING PIPELINE")
    print("-" * 80)

    feature_types, encoding_strategy = feature_analyzer.analyze(X_train)
    
    steps = [
        ('missing_handler', UniversalMissingValueHandler()),
        ('categorical_encoder', SmartCategoricalEncoder(encoding_strategy=encoding_strategy)),
        ('outlier_handler', UniversalOutlierHandler(iqr_multiplier=3.0)),
        ('feature_engineer', UniversalFeatureEngineer(feature_types=feature_types)),
        ('scaler', RobustScaler()),
    ]

    pipeline = Pipeline(steps)
    print("✓ Pipeline created with steps:")
    for name, _ in steps:
        print(f"   - {name}")

    print("\n✓ Fitting pipeline on training data...")
    pipeline.fit(X_train, y_train)
    
    return pipeline, feature_types


# ============================================================================
# 5. SMOTE - ONLY OVERSAMPLE MINORITY ATTACK CLASSES
# ============================================================================

def apply_smart_smote(X_train, y_train, normal_class_idx, label_encoder):
    """
    Apply SMOTE intelligently:
    - NEVER oversample the normal class
    - Only oversample minority ATTACK classes
    """
    print("\n[3.1] APPLYING SMART SMOTE (Attack Classes Only)")
    print("-" * 80)
    
    class_counts = Counter(y_train)
    print(f"✓ Before SMOTE:")
    for cls, count in sorted(class_counts.items()):
        label_name = label_encoder.classes_[cls] if cls < len(label_encoder.classes_) else f"Class {cls}"
        is_normal = cls == normal_class_idx
        marker = " ← NORMAL (will NOT be oversampled)" if is_normal else ""
        print(f"   Class {cls} ({label_name}): {count:,}{marker}")
    
    # Determine target counts for SMOTE
    # Strategy: Bring minority attack classes up, but never touch normal
    if normal_class_idx is not None:
        normal_count = class_counts.get(normal_class_idx, 0)
        
        # Find the maximum attack class count (excluding normal)
        attack_counts = {k: v for k, v in class_counts.items() if k != normal_class_idx}
        
        if not attack_counts:
            print("⚠ No attack classes found, skipping SMOTE")
            return X_train, y_train
        
        max_attack_count = max(attack_counts.values())
        
        # Target: bring all attack classes to the max attack count
        # But cap it at normal_count to avoid extreme imbalance
        target_attack_count = min(max_attack_count * 2, normal_count // 2)
        target_attack_count = max(target_attack_count, max_attack_count)  # At least max
        
        # Build sampling strategy
        sampling_strategy = {}
        for cls, count in class_counts.items():
            if cls == normal_class_idx:
                # Keep normal class as-is (don't oversample)
                sampling_strategy[cls] = count
            else:
                # Oversample attack classes if they're below target
                sampling_strategy[cls] = max(count, target_attack_count)
        
        print(f"\n✓ SMOTE strategy (preserving normal class):")
        for cls, target in sorted(sampling_strategy.items()):
            current = class_counts[cls]
            label_name = label_encoder.classes_[cls] if cls < len(label_encoder.classes_) else f"Class {cls}"
            change = target - current
            if change > 0:
                print(f"   Class {cls} ({label_name}): {current:,} → {target:,} (+{change:,})")
            else:
                print(f"   Class {cls} ({label_name}): {current:,} (unchanged)")
    else:
        # Fallback: use default SMOTE behavior
        print("⚠ Normal class index unknown, using default SMOTE")
        sampling_strategy = 'auto'
    
    # Apply SMOTE
    min_class_count = min(class_counts.values())
    smote_k = min(5, min_class_count - 1) if min_class_count > 1 else 1
    
    if smote_k <= 0:
        print("⚠ Not enough samples for SMOTE, skipping")
        return X_train, y_train
    
    try:
        smote = BorderlineSMOTE(
            sampling_strategy=sampling_strategy,
            random_state=RANDOM_STATE, 
            k_neighbors=smote_k
        )
        X_balanced, y_balanced = smote.fit_resample(X_train, y_train)
        
        print(f"\n✓ After SMOTE:")
        new_counts = Counter(y_balanced)
        for cls, count in sorted(new_counts.items()):
            label_name = label_encoder.classes_[cls] if cls < len(label_encoder.classes_) else f"Class {cls}"
            print(f"   Class {cls} ({label_name}): {count:,}")
        
        print(f"\n✓ Total samples: {len(X_train):,} → {len(X_balanced):,}")
        
        return X_balanced, y_balanced
        
    except Exception as e:
        print(f"⚠ SMOTE failed: {e}")
        print("   Continuing without SMOTE...")
        return X_train, y_train


# ============================================================================
# 6. OPTIMIZED RANDOM FOREST (with anomaly-aware evaluation)
# ============================================================================

class OptimizedRandomForest:
    def __init__(self):
        self.model = None
        self.best_params = None

    def train(self, X_train, y_train, quick_tune=True):
        print("\n[4] TRAINING RANDOM FOREST")
        print("-" * 80)

        start_time = time.time()

        if quick_tune:
            print("✓ Using optimized hyperparameters...")
            self.model = RandomForestClassifier(
                n_estimators=300, max_depth=30, min_samples_split=5,
                min_samples_leaf=2, max_features='sqrt', class_weight='balanced',
                bootstrap=True, oob_score=True, n_jobs=-1,
                random_state=RANDOM_STATE, verbose=0
            )
            self.model.fit(X_train, y_train)
            print(f"✓ OOB Score: {self.model.oob_score_:.4f}")
        else:
            from sklearn.model_selection import RandomizedSearchCV
            print("✓ Performing randomized search...")
            param_dist = {
                'n_estimators': [200, 300, 400], 'max_depth': [20, 30, 40],
                'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2'],
                'class_weight': ['balanced', 'balanced_subsample']
            }
            rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
            search = RandomizedSearchCV(rf, param_dist, n_iter=20, cv=3,
                scoring='f1_weighted', n_jobs=-1, random_state=RANDOM_STATE, verbose=1)
            search.fit(X_train, y_train)
            self.model = search.best_estimator_
            self.best_params = search.best_params_

        print(f"✓ Training completed in {time.time() - start_time:.2f}s")
        return self.model

    def evaluate(self, X_test, y_test, normal_class_idx=None, label_names=None):
        print("\n[4.1] EVALUATING RANDOM FOREST")
        print("-" * 40)

        start_time = time.time()
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)
        inference_time = (time.time() - start_time) / len(X_test) * 1000

        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba, normal_class_idx)
        metrics['inference_time'] = inference_time
        metrics['predictions'] = y_pred
        metrics['probabilities'] = y_pred_proba
        self._print_metrics(metrics, normal_class_idx)
        return metrics

    def _calculate_metrics(self, y_true, y_pred, y_pred_proba, normal_class_idx=None):
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'roc_auc': self._safe_roc_auc(y_true, y_pred_proba)
        }
        # Add anomaly-specific metrics
        if normal_class_idx is not None:
            y_true_binary = (y_true != normal_class_idx).astype(int)
            y_pred_binary = (y_pred != normal_class_idx).astype(int)
            metrics['attack_precision'] = precision_score(y_true_binary, y_pred_binary, zero_division=0)
            metrics['attack_recall'] = recall_score(y_true_binary, y_pred_binary, zero_division=0)
            metrics['attack_f1'] = f1_score(y_true_binary, y_pred_binary, zero_division=0)
        return metrics

    def _safe_roc_auc(self, y_true, y_pred_proba):
        try:
            if len(np.unique(y_true)) > 1 and y_pred_proba.shape[1] > 1:
                return roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='weighted')
            elif len(np.unique(y_true)) == 2 and y_pred_proba.shape[1] == 2:
                return roc_auc_score(y_true, y_pred_proba[:, 1], average='weighted')
            return None
        except:
            return None

    def _print_metrics(self, metrics, normal_class_idx=None):
        print(f"✓ Accuracy:  {metrics['accuracy']:.4f}")
        print(f"✓ Precision: {metrics['precision']:.4f}")
        print(f"✓ Recall:    {metrics['recall']:.4f}")
        print(f"✓ F1-Score:  {metrics['f1_score']:.4f}")
        if metrics.get('roc_auc'): print(f"✓ ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"✓ Inference: {metrics['inference_time']:.2f} ms/sample")
        if normal_class_idx is not None:
            print(f"\n  [ANOMALY DETECTION METRICS]")
            print(f"  ✓ Attack Precision: {metrics.get('attack_precision', 0):.4f}")
            print(f"  ✓ Attack Recall:    {metrics.get('attack_recall', 0):.4f}")
            print(f"  ✓ Attack F1-Score:  {metrics.get('attack_f1', 0):.4f}")

    def get_feature_importance(self, feature_names=None, top_n=20):
        importances = self.model.feature_importances_
        actual_n = min(top_n, len(importances))
        indices = np.argsort(importances)[::-1][:actual_n]
        plt.figure(figsize=(12, 6))
        plt.title(f"Top {actual_n} Feature Importances - Random Forest", fontsize=14, fontweight='bold')
        plt.bar(range(actual_n), importances[indices], color='steelblue', alpha=0.8)
        if feature_names and len(feature_names) == len(importances):
            labels = [feature_names[i] for i in indices]
            plt.xticks(range(actual_n), labels, rotation=45, ha='right')
        else:
            plt.xticks(range(actual_n), [f'Feature {i}' for i in indices], rotation=45, ha='right')
        plt.xlabel('Features'); plt.ylabel('Importance'); plt.grid(axis='y', alpha=0.3)
        plt.tight_layout(); plt.savefig('rf_feature_importance.png', dpi=300, bbox_inches='tight')
        print("✓ Feature importance plot saved"); plt.close()


class OptimizedXGBoost:
    def __init__(self):
        self.model = None

    def train(self, X_train, y_train, X_val=None, y_val=None, quick_tune=True):
        print("\n[5] TRAINING XGBOOST")
        print("-" * 80)
        start_time = time.time()
        n_classes = len(np.unique(y_train))
        objective = 'multi:softprob' if n_classes > 2 else 'binary:logistic'
        eval_metric = 'mlogloss' if n_classes > 2 else 'logloss'
        
        xgb_params = {
            'n_estimators': 500, 'learning_rate': 0.05, 'max_depth': 7,
            'min_child_weight': 3, 'gamma': 0.1, 'subsample': 0.8,
            'colsample_bytree': 0.8, 'reg_alpha': 0.1, 'reg_lambda': 1.0,
            'random_state': RANDOM_STATE, 'n_jobs': -1,
            'objective': objective, 'eval_metric': eval_metric, 'use_label_encoder': False
        }
        
        if n_classes == 2:
            counts = np.bincount(y_train)
            if counts[1] > 0:
                xgb_params['scale_pos_weight'] = counts[0] / counts[1]
        
        self.model = XGBClassifier(**xgb_params)
        if X_val is not None:
            self.model.set_params(early_stopping_rounds=50)
            self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        else:
            self.model.fit(X_train, y_train)
        print(f"✓ Training completed in {time.time() - start_time:.2f}s")
        return self.model

    def evaluate(self, X_test, y_test, normal_class_idx=None):
        print("\n[5.1] EVALUATING XGBOOST")
        print("-" * 40)
        start_time = time.time()
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)
        inference_time = (time.time() - start_time) / len(X_test) * 1000
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'inference_time': inference_time, 'predictions': y_pred, 'probabilities': y_pred_proba
        }
        try:
            metrics['roc_auc'] = OptimizedRandomForest()._safe_roc_auc(y_test, y_pred_proba)
        except:
            metrics['roc_auc'] = None
            
        if normal_class_idx is not None:
            y_true_bin = (y_test != normal_class_idx).astype(int)
            y_pred_bin = (y_pred != normal_class_idx).astype(int)
            metrics['attack_precision'] = precision_score(y_true_bin, y_pred_bin, zero_division=0)
            metrics['attack_recall'] = recall_score(y_true_bin, y_pred_bin, zero_division=0)
            metrics['attack_f1'] = f1_score(y_true_bin, y_pred_bin, zero_division=0)
        
        print(f"✓ Accuracy: {metrics['accuracy']:.4f}  Precision: {metrics['precision']:.4f}")
        print(f"✓ Recall: {metrics['recall']:.4f}  F1-Score: {metrics['f1_score']:.4f}")
        if metrics.get('roc_auc'): print(f"✓ ROC-AUC: {metrics['roc_auc']:.4f}")
        if normal_class_idx is not None:
            print(f"  [ANOMALY] Attack F1: {metrics.get('attack_f1', 0):.4f}")
        return metrics


class OptimizedCNNLSTM:
    def __init__(self, input_shape, num_classes):
        self.model = None
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.history = None

    def build_model(self):
        """Build improved CNN-LSTM architecture"""
        print("\n[6] BUILDING ENHANCED CNN-LSTM")
        print("-" * 80)

        inputs = layers.Input(shape=(self.input_shape,))
        x = layers.Reshape((self.input_shape, 1))(inputs)

        # CNN Block 1
        x = layers.Conv1D(64, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv1D(64, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(0.25)(x)

        # CNN Block 2
        x = layers.Conv1D(128, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv1D(128, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(0.25)(x)

        # Bidirectional LSTM
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
        x = layers.Dropout(0.3)(x)

        # Attention mechanism
        attention_score = layers.Dense(1, activation='tanh')(x)
        attention_weights = layers.Softmax(axis=1)(attention_score)
        context_vector = layers.Multiply()([x, attention_weights])
        def sum_over_time(xin):
            return tf.reduce_sum(xin, axis=1)
        x = layers.Lambda(sum_over_time, output_shape=(256,))(context_vector)

        # Dense layers
        x = layers.Dense(128, activation='relu',
                        kernel_regularizer=regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)

        x = layers.Dense(64, activation='relu',
                        kernel_regularizer=regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)

        # Output
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)

        model = models.Model(inputs=inputs, outputs=outputs)

        optimizer = keras.optimizers.Adam(learning_rate=0.001)
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        self.model = model
        print("✓ Model built successfully")
        self.model.summary()
        print(f"✓ Total parameters: {model.count_params():,}")

        return model

    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=256):
        print("\n[6.1] TRAINING CNN-LSTM")
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-7),
            ModelCheckpoint('best_cnn_lstm_model.h5', monitor='val_loss', save_best_only=True, verbose=0)
        ]
        start_time = time.time()
        self.history = self.model.fit(X_train, y_train, validation_data=(X_val, y_val),
            epochs=epochs, batch_size=batch_size, callbacks=callbacks, verbose=1,
            class_weight=self._compute_class_weights(y_train))
        print(f"\n✓ Training completed in {time.time() - start_time:.2f}s")
        self._plot_history()
        return self.history

    def _compute_class_weights(self, y):
        counts = np.bincount(y)
        total = len(y)
        return {i: total / (len(counts) * c) if c > 0 else 0.001 for i, c in enumerate(counts)}

    def evaluate(self, X_test, y_test, normal_class_idx=None):
        print("\n[6.2] EVALUATING CNN-LSTM")
        start_time = time.time()
        y_pred_proba = self.model.predict(X_test, verbose=0, batch_size=512)
        y_pred = np.argmax(y_pred_proba, axis=1)
        inference_time = (time.time() - start_time) / len(X_test) * 1000
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'inference_time': inference_time, 'predictions': y_pred, 'probabilities': y_pred_proba
        }
        try:
            metrics['roc_auc'] = OptimizedRandomForest()._safe_roc_auc(y_test, y_pred_proba)
        except:
            metrics['roc_auc'] = None
            
        if normal_class_idx is not None:
            y_true_bin = (y_test != normal_class_idx).astype(int)
            y_pred_bin = (y_pred != normal_class_idx).astype(int)
            metrics['attack_precision'] = precision_score(y_true_bin, y_pred_bin, zero_division=0)
            metrics['attack_recall'] = recall_score(y_true_bin, y_pred_bin, zero_division=0)
            metrics['attack_f1'] = f1_score(y_true_bin, y_pred_bin, zero_division=0)
        
        print(f"✓ Accuracy: {metrics['accuracy']:.4f}  F1: {metrics['f1_score']:.4f}")
        if normal_class_idx is not None:
            print(f"  [ANOMALY] Attack F1: {metrics.get('attack_f1', 0):.4f}")
        return metrics

    def _plot_history(self):
        if not self.history: return
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(self.history.history['loss'], label='Train'); axes[0].plot(self.history.history['val_loss'], label='Val')
        axes[0].set_title('Loss'); axes[0].legend()
        axes[1].plot(self.history.history['accuracy'], label='Train'); axes[1].plot(self.history.history['val_accuracy'], label='Val')
        axes[1].set_title('Accuracy'); axes[1].legend()
        plt.tight_layout(); plt.savefig('cnn_lstm_training_history.png', dpi=300); plt.close()


# ============================================================================
# 7. VISUALIZATION
# ============================================================================

def plot_confusion_matrix(y_true, y_pred, labels, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(f'Confusion Matrix - {model_name}'); plt.ylabel('True'); plt.xlabel('Predicted')
    plt.xticks(rotation=45, ha='right'); plt.tight_layout()
    plt.savefig(f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png', dpi=300); plt.close()

def compare_all_models(results_dict, normal_class_idx=None):
    print("\n[7] MODEL COMPARISON")
    print("=" * 80)
    df = pd.DataFrame(results_dict).T
    cols = ['accuracy', 'precision', 'recall', 'f1_score', 'inference_time']
    if normal_class_idx is not None:
        cols.extend(['attack_precision', 'attack_recall', 'attack_f1'])
    cols = [c for c in cols if c in df.columns]
    print(df[cols].to_string())
    print(f"\n🏆 Best F1: {df['f1_score'].idxmax()} ({df['f1_score'].max():.4f})")
    if 'attack_f1' in df.columns:
        print(f"🏆 Best Attack F1: {df['attack_f1'].idxmax()} ({df['attack_f1'].max():.4f})")
    return df


# ============================================================================
# 8. MAIN FUNCTION
# ============================================================================

def main():
    DATASET_PATH = 'wustl-ehms-2020_with_attacks_categories.csv'
    USE_SMOTE = True
    QUICK_TUNE = True
    BINARY_MODE = False  # Set True for binary (Normal vs Attack) classification

    print("\n" + "=" * 80)
    print("STARTING FIXED ANOMALY DETECTION PIPELINE")
    print("=" * 80)

    try:
        df = load_and_prepare_data(DATASET_PATH)
        
        # Split with normal class tracking
        X_train, X_val, X_test, y_train, y_val, y_test, label_encoder, normal_class_idx = \
            initial_data_split(df, target_col='label', binary_mode=BINARY_MODE)
        
        print(f"\n✓ Normal class index: {normal_class_idx}")
        if normal_class_idx is not None:
            print(f"  Label: '{label_encoder.classes_[normal_class_idx]}'")

        analyzer = FeatureTypeAnalyzer(cardinality_threshold=10)
        pipeline, feature_types = create_universal_pipeline(X_train, y_train, analyzer)

        print("\n✓ Transforming data...")
        X_train_proc = pipeline.transform(X_train)
        X_val_proc = pipeline.transform(X_val)
        X_test_proc = pipeline.transform(X_test)
        
        if isinstance(X_train_proc, pd.DataFrame): X_train_proc = X_train_proc.values
        if isinstance(X_val_proc, pd.DataFrame): X_val_proc = X_val_proc.values
        if isinstance(X_test_proc, pd.DataFrame): X_test_proc = X_test_proc.values

        # SMOTE - only oversample attack classes
        if USE_SMOTE:
            X_train_bal, y_train_bal = apply_smart_smote(
                X_train_proc, y_train, normal_class_idx, label_encoder)
        else:
            X_train_bal, y_train_bal = X_train_proc, y_train

        # Train models with normal_class_idx for proper evaluation
        rf = OptimizedRandomForest()
        rf.train(X_train_bal, y_train_bal, quick_tune=QUICK_TUNE)
        rf_results = rf.evaluate(X_test_proc, y_test, normal_class_idx)
        
        xgb_model = OptimizedXGBoost()
        xgb_model.train(X_train_bal, y_train_bal, X_val_proc, y_val, quick_tune=QUICK_TUNE)
        xgb_results = xgb_model.evaluate(X_test_proc, y_test, normal_class_idx)
        
        cnn = OptimizedCNNLSTM(X_train_bal.shape[1], len(np.unique(y_train)))
        cnn.build_model()
        cnn.train(X_train_bal, y_train_bal, X_val_proc, y_val, epochs=100, batch_size=256)
        cnn_results = cnn.evaluate(X_test_proc, y_test, normal_class_idx)

        all_results = {'Random Forest': rf_results, 'XGBoost': xgb_results, 'CNN-LSTM': cnn_results}
        compare_all_models(all_results, normal_class_idx)
        
        for name, res in all_results.items():
            plot_confusion_matrix(y_test, res['predictions'], label_encoder.classes_, name)

        # Save
        os.makedirs('models', exist_ok=True)
        joblib.dump(pipeline, 'models/universal_preprocessor.pkl')
        joblib.dump(rf.model, 'models/random_forest_model.pkl')
        joblib.dump(xgb_model.model, 'models/xgboost_model.pkl')
        cnn.model.save('models/cnn_lstm_model.h5')
        joblib.dump(label_encoder, 'models/label_encoder.pkl')
        joblib.dump({'normal_class_idx': normal_class_idx}, 'models/anomaly_config.pkl')
        
        print("\n✅ PIPELINE COMPLETED - Normal class handled correctly!")

    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback; traceback.print_exc()

if __name__ == "__main__":
    main()