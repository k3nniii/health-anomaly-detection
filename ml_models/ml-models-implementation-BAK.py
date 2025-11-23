"""
Healthcare Network Anomaly Detection - FULLY OPTIMIZED Pipeline
Prevents data leakage and maximizes model performance

Key Improvements:
- No data leakage (proper train-test isolation)
- Sklearn pipelines for reproducibility
- Advanced feature engineering
- Efficient hyperparameter tuning
- Comprehensive evaluation metrics
- Production-ready code structure
- All syntax errors fixed
- Enhanced model architectures

Authors: Ng Ao Yu, Heng Xiang Fan, Dylan Goh, Yeo Hiong Kai, Kenneth Koh, Jay Lim
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                            f1_score, roc_auc_score, confusion_matrix,
                            classification_report, roc_curve, auc)
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFECV
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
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
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

print("=" * 80)
print("OPTIMIZED HEALTHCARE NETWORK ANOMALY DETECTION SYSTEM")
print("=" * 80)


# ============================================================================
# 1. CUSTOM TRANSFORMERS (NO DATA LEAKAGE)
# ============================================================================

class MissingValueHandler(BaseEstimator, TransformerMixin):
    """Handle missing values with strategy based on feature type"""

    def __init__(self, strategy='median'):
        self.strategy = strategy
        self.fill_values_ = {}

    def fit(self, X, y=None):
        """Learn fill values from training data only"""
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X

        # Ensure all columns are numeric before calculating fill values
        # This is a safeguard, as load_and_prepare_data should handle it.
        for col in X_df.columns:
            if X_df[col].dtype == 'object':
                X_df[col] = pd.to_numeric(X_df[col], errors='coerce')

        for col in X_df.columns:
            if self.strategy == 'median':
                self.fill_values_[col] = X_df[col].median()
            elif self.strategy == 'mean':
                self.fill_values_[col] = X_df[col].mean()
            elif self.strategy == 'mode':
                # Mode might be non-numeric if col has mixed types. Take the first mode.
                mode_val = X_df[col].mode()
                self.fill_values_[col] = mode_val[0] if not mode_val.empty else 0
        return self

    def transform(self, X):
        """Apply learned fill values"""
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()

        for col in X_df.columns:
            # Ensure column is numeric before filling, coere any non-numeric to NaN first
            if X_df[col].dtype == 'object':
                X_df[col] = pd.to_numeric(X_df[col], errors='coerce')

            if col in self.fill_values_:
                X_df[col].fillna(self.fill_values_[col], inplace=True)

        return X_df.values if not isinstance(X, pd.DataFrame) else X_df


class OutlierHandler(BaseEstimator, TransformerMixin):
    """Handle outliers using IQR method - learns bounds from training data only"""

    def __init__(self, iqr_multiplier=3.0):
        self.iqr_multiplier = iqr_multiplier
        self.bounds_ = {}

    def fit(self, X, y=None):
        """Learn outlier bounds from training data only"""
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X

        # Ensure all columns are numeric before calculating quantiles
        for col in X_df.columns:
            if X_df[col].dtype == 'object':
                X_df[col] = pd.to_numeric(X_df[col], errors='coerce')

        for col in X_df.columns:
            # Only apply to numeric columns
            if pd.api.types.is_numeric_dtype(X_df[col]):
                Q1 = X_df[col].quantile(0.25)
                Q3 = X_df[col].quantile(0.75)
                IQR = Q3 - Q1

                lower = Q1 - self.iqr_multiplier * IQR
                upper = Q3 + self.iqr_multiplier * IQR

                self.bounds_[col] = (lower, upper)

        return self

    def transform(self, X):
        """Apply learned bounds to clip outliers"""
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()

        for col in X_df.columns:
            # Ensure column is numeric before clipping
            if X_df[col].dtype == 'object':
                X_df[col] = pd.to_numeric(X_df[col], errors='coerce')

            if col in self.bounds_:
                if pd.api.types.is_numeric_dtype(X_df[col]):
                    lower, upper = self.bounds_[col]
                    X_df[col] = X_df[col].clip(lower=lower, upper=upper)

        return X_df.values if not isinstance(X, pd.DataFrame) else X_df


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create advanced features - stateless transformation"""

    def __init__(self, feature_names=None):
        self.feature_names = feature_names
        self.output_feature_names_ = None

    def fit(self, X, y=None):
        """No fitting needed - stateless transformation"""
        return self

    def transform(self, X):
        """Create new features"""
        # Ensure X is a DataFrame for easy column access
        X_df = pd.DataFrame(X, columns=self.feature_names) if self.feature_names else pd.DataFrame(X)
        X_new = X_df.copy()

        # Ensure relevant columns are numeric before creating new features
        numeric_cols_for_fe = ['fwd_packets', 'bwd_packets', 'total_fwd_packets',
                               'total_bwd_packets', 'flow_duration',
                               'total_length_fwd_packets', 'total_length_bwd_packets']
        for col in numeric_cols_for_fe:
            if col in X_new.columns and X_new[col].dtype == 'object':
                X_new[col] = pd.to_numeric(X_new[col], errors='coerce')

        # Network traffic ratios
        if 'fwd_packets' in X_new.columns and 'bwd_packets' in X_new.columns:
            X_new['packet_ratio'] = X_new['fwd_packets'] / (X_new['bwd_packets'].replace(0, 1e-6) + 1e-6) # Avoid div by zero
            X_new['packet_diff'] = X_new['fwd_packets'] - X_new['bwd_packets']

        if 'total_fwd_packets' in X_new.columns and 'total_bwd_packets' in X_new.columns:
            X_new['total_packets'] = X_new['total_fwd_packets'] + X_new['total_bwd_packets']
            X_new['fwd_bwd_ratio'] = X_new['total_fwd_packets'] / (X_new['total_bwd_packets'].replace(0, 1e-6) + 1e-6) # Avoid div by zero

        # Time-based features
        if 'flow_duration' in X_new.columns:
            if 'total_fwd_packets' in X_new.columns:
                X_new['packets_per_sec'] = X_new['total_fwd_packets'] / (X_new['flow_duration'].replace(0, 1e-6) + 1e-6)
            if 'total_length_fwd_packets' in X_new.columns:
                X_new['bytes_per_sec'] = X_new['total_length_fwd_packets'] / (X_new['flow_duration'].replace(0, 1e-6) + 1e-6)

        # Packet size statistics
        if 'total_length_fwd_packets' in X_new.columns and 'total_fwd_packets' in X_new.columns:
            X_new['avg_fwd_packet_size'] = X_new['total_length_fwd_packets'] / (X_new['total_fwd_packets'].replace(0, 1e-6) + 1e-6)

        if 'total_length_bwd_packets' in X_new.columns and 'total_bwd_packets' in X_new.columns:
            X_new['avg_bwd_packet_size'] = X_new['total_length_bwd_packets'] / (X_new['total_bwd_packets'].replace(0, 1e-6) + 1e-6)

        # Flag ratios
        flag_columns = [col for col in X_new.columns if 'flag' in col.lower() and pd.api.types.is_numeric_dtype(X_new[col])]
        if len(flag_columns) > 1:
            X_new['flag_sum'] = X_new[flag_columns].sum(axis=1)

        # Fill any NaNs created during feature engineering before returning
        X_new.fillna(0, inplace=True) # Or a more appropriate strategy

        return X_new.values
    def get_feature_names_out(self, input_features=None):
        """Get output feature names"""
        # Create dummy data with correct feature names for transformation
        if input_features is not None:
            X_dummy = pd.DataFrame(np.zeros((1, len(input_features))), columns=input_features)
            # Transform to get new features and their names
            X_transformed_df = pd.DataFrame(self.transform(X_dummy))
            # Since transform returns numpy array, it loses column names.
            # We need to manually reconstruct feature names based on the logic.
            # This is a bit tricky for dynamic feature engineering.
            # For this example, we'll return generic names, but in a real-world scenario,
            # you'd manage these names more explicitly if needed downstream.
            original_cols = list(input_features)
            # Add names for features engineered above
            engineered_feature_names = []
            if 'fwd_packets' in original_cols and 'bwd_packets' in original_cols:
                engineered_feature_names.extend(['packet_ratio', 'packet_diff'])
            if 'total_fwd_packets' in original_cols and 'total_bwd_packets' in original_cols:
                engineered_feature_names.extend(['total_packets', 'fwd_bwd_ratio'])
            if 'flow_duration' in original_cols:
                if 'total_fwd_packets' in original_cols:
                    engineered_feature_names.append('packets_per_sec')
                if 'total_length_fwd_packets' in original_cols:
                    engineered_feature_names.append('bytes_per_sec')
            if 'total_length_fwd_packets' in original_cols and 'total_fwd_packets' in original_cols:
                engineered_feature_names.append('avg_fwd_packet_size')
            if 'total_length_bwd_packets' in original_cols and 'total_bwd_packets' in original_cols:
                engineered_feature_names.append('avg_bwd_packet_size')
            flag_columns_in_input = [col for col in original_cols if 'flag' in col.lower()]
            if len(flag_columns_in_input) > 1:
                engineered_feature_names.append('flag_sum')

            return original_cols + engineered_feature_names # This assumes ordering is preserved and no features are dropped. This might need refinement.
        return None # Return None if input_features is not provided


class FeatureSelector(BaseEstimator, TransformerMixin):
    """Select best features using mutual information"""

    def __init__(self, k=50, method='mutual_info'):
        self.k = k
        self.method = method
        self.selector_ = None
        self.selected_indices_ = None

    def fit(self, X, y):
        """Select features based on training data"""
        if self.method == 'mutual_info':
            # Ensure X contains only numeric data
            X_numeric = pd.DataFrame(X).apply(pd.to_numeric, errors='coerce').values
            # Drop columns that are all NaN after conversion
            X_numeric = X_numeric[:, ~np.isnan(X_numeric).all(axis=0)]
            self.selector_ = SelectKBest(score_func=mutual_info_classif, k=min(self.k, X_numeric.shape[1]))
            self.selector_.fit(X_numeric, y)
            self.selected_indices_ = self.selector_.get_support(indices=True)

        return self

    def transform(self, X):
        """Apply feature selection"""
        if self.selector_ is not None:
            # Ensure X contains only numeric data for transformation
            X_numeric = pd.DataFrame(X).apply(pd.to_numeric, errors='coerce').values
            X_numeric = X_numeric[:, ~np.isnan(X_numeric).all(axis=0)] # Align with what fit saw
            return self.selector_.transform(X_numeric)
        return X


# ============================================================================
# 2. DATA LOADING AND INITIAL PREPARATION
# ============================================================================

def load_and_prepare_data(filepath):
    """Load dataset and perform initial exploration and cleaning"""
    print("\n[1] LOADING DATA")
    print("-" * 80)

    df = pd.read_csv(filepath)
    print(f"✓ Dataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")

    # --- NEW: Data Cleaning for Numeric Conversion ---
    print("\n[1.1] PERFORMING INITIAL DATA CLEANING")
    print("-" * 80)

    original_cols = df.columns.tolist()
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    object_cols = df.select_dtypes(include='object').columns.tolist()

    if 'label' in object_cols: # Don't try to convert target if it's object (will be LabelEncoded later)
        object_cols.remove('label')

    problematic_cols = []
    for col in object_cols:
        # Attempt to convert to numeric, coercing errors to NaN
        df[col] = pd.to_numeric(df[col], errors='coerce')
        if df[col].isnull().sum() > 0: # If NaNs were introduced, it means there were non-numeric values
            problematic_cols.append(col)

    if problematic_cols:
        print(f"⚠ Non-numeric values converted to NaN in columns: {', '.join(problematic_cols)}")
    else:
        print("✓ No non-numeric values found in object columns requiring coercion.")

    # Drop columns that are entirely NaN after conversion (if any)
    initial_shape = df.shape
    df.dropna(axis=1, how='all', inplace=True)
    if df.shape[1] < initial_shape[1]:
        print(f"✓ Dropped {initial_shape[1] - df.shape[1]} columns that became entirely NaN after cleaning.")


    # Display class distribution
    if 'label' in df.columns:
        print("\n✓ Target distribution:")
        class_dist = df['label'].value_counts()
        for label, count in class_dist.items():
            print(f"   {label}: {count:,} ({count/len(df)*100:.2f}%)")

    # Check for missing values (now including those introduced by coercion)
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"\n⚠ Missing values found: {missing.sum():,}")
        print("   These will be handled by the MissingValueHandler in the pipeline.")
    else:
        print("\n✓ No missing values after initial cleaning.")

    return df


def initial_data_split(df, target_col='label', test_size=0.2, val_size=0.15):
    """Perform initial train/val/test split BEFORE any preprocessing"""
    print("\n[2] SPLITTING DATA (BEFORE PREPROCESSING)")
    print("-" * 80)

    # Separate features and target
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found!")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Encode target
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # First split: train+val vs test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y_encoded,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y_encoded
    )

    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_size_adjusted,
        random_state=RANDOM_STATE,
        stratify=y_trainval
    )

    print(f"✓ Training set:   {X_train.shape[0]:,} samples ({len(X_train)/len(df)*100:.1f}%)")
    print(f"✓ Validation set: {X_val.shape[0]:,} samples ({len(X_val)/len(df)*100:.1f}%)")
    print(f"✓ Test set:       {X_test.shape[0]:,} samples ({len(X_test)/len(df)*100:.1f}%)")

    # Check class balance
    print(f"\n✓ Training set class distribution:")
    for cls, count in Counter(y_train).items():
        print(f"   Class {label_encoder.classes_[cls]}: {count:,} ({count/len(y_train)*100:.1f}%)")

    return X_train, X_val, X_test, y_train, y_val, y_test, label_encoder


# ============================================================================
# 3. OPTIMIZED PREPROCESSING PIPELINE
# ============================================================================

def create_preprocessing_pipeline(feature_names, use_feature_selection=True, k_features=50):
    """Create sklearn pipeline that prevents data leakage"""
    print("\n[3] CREATING PREPROCESSING PIPELINE")
    print("-" * 80)

    steps = [
        ('missing_handler', MissingValueHandler(strategy='median')),
        ('outlier_handler', OutlierHandler(iqr_multiplier=3.0)),
        ('feature_engineer', FeatureEngineer(feature_names=feature_names)),
        ('scaler', RobustScaler()),
    ]

    if use_feature_selection:
        steps.append(('feature_selector', FeatureSelector(k=k_features)))

    pipeline = Pipeline(steps)

    print("✓ Pipeline created with steps:")
    for name, _ in steps:
        print(f"   - {name}")

    return pipeline


# ============================================================================
# 4. OPTIMIZED RANDOM FOREST WITH SMART TUNING
# ============================================================================

class OptimizedRandomForest:
    """Random Forest with efficient hyperparameter tuning"""

    def __init__(self):
        self.model = None
        self.best_params = None

    def train(self, X_train, y_train, quick_tune=True):
        """Train with smart hyperparameter selection"""
        print("\n[4] TRAINING RANDOM FOREST")
        print("-" * 80)

        start_time = time.time()

        if quick_tune:
            print("✓ Using optimized hyperparameters...")
            self.model = RandomForestClassifier(
                n_estimators=300,
                max_depth=30,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                class_weight='balanced',
                bootstrap=True,
                oob_score=True,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbose=0
            )
            self.model.fit(X_train, y_train)

            print(f"✓ OOB Score: {self.model.oob_score_:.4f}")
        else:
            from sklearn.model_selection import RandomizedSearchCV

            print("✓ Performing randomized search...")
            param_dist = {
                'n_estimators': [200, 300, 400],
                'max_depth': [20, 30, 40],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2'],
                'class_weight': ['balanced', 'balanced_subsample']
            }

            rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
            search = RandomizedSearchCV(
                rf, param_dist, n_iter=20, cv=3,
                scoring='f1_weighted', n_jobs=-1,
                random_state=RANDOM_STATE, verbose=1
            )
            search.fit(X_train, y_train)

            self.model = search.best_estimator_
            self.best_params = search.best_params_
            print(f"✓ Best params: {self.best_params}")

        training_time = time.time() - start_time
        print(f"✓ Training completed in {training_time:.2f}s")

        return self.model

    def evaluate(self, X_test, y_test, label_names=None):
        """Comprehensive evaluation"""
        print("\n[4.1] EVALUATING RANDOM FOREST")
        print("-" * 40)

        start_time = time.time()
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)
        inference_time = (time.time() - start_time) / len(X_test) * 1000

        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        metrics['inference_time'] = inference_time
        metrics['predictions'] = y_pred
        metrics['probabilities'] = y_pred_proba

        self._print_metrics(metrics)

        return metrics

    def _calculate_metrics(self, y_true, y_pred, y_pred_proba):
        """Calculate comprehensive metrics"""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'roc_auc': self._safe_roc_auc(y_true, y_pred_proba)
        }

    def _safe_roc_auc(self, y_true, y_pred_proba):
        """Calculate ROC AUC safely"""
        try:
            # Check if there are multiple classes in y_true and y_pred_proba.shape[1] > 1
            if len(np.unique(y_true)) > 1 and y_pred_proba.shape[1] > 1:
                return roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='weighted')
            elif len(np.unique(y_true)) == 2 and y_pred_proba.shape[1] == 2:
                # For binary classification, use probability of the positive class
                return roc_auc_score(y_true, y_pred_proba[:, 1], average='weighted')
            elif len(np.unique(y_true)) == 2 and y_pred_proba.shape[1] == 1:
                # If only one probability column is returned for binary
                return roc_auc_score(y_true, y_pred_proba, average='weighted')
            else:
                return None # Cannot compute ROC AUC for single class or invalid shapes
        except Exception as e:
            print(f"Error calculating ROC AUC: {e}")
            return None

    def _print_metrics(self, metrics):
        """Print metrics in formatted way"""
        print(f"✓ Accuracy:  {metrics['accuracy']:.4f}")
        print(f"✓ Precision: {metrics['precision']:.4f}")
        print(f"✓ Recall:    {metrics['recall']:.4f}")
        print(f"✓ F1-Score:  {metrics['f1_score']:.4f}")
        if metrics.get('roc_auc') is not None:
            print(f"✓ ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"✓ Inference: {metrics['inference_time']:.2f} ms/sample")

    def get_feature_importance(self, feature_names=None, top_n=20):
        """Plot feature importance (Fixed for shape mismatch)"""
        importances = self.model.feature_importances_
        
        # FIX: Calculate actual_n to be the smaller of top_n OR total available features
        num_features = len(importances)
        actual_n = min(top_n, num_features)
        
        # Slice using actual_n
        indices = np.argsort(importances)[::-1][:actual_n]

        plt.figure(figsize=(12, 6))
        plt.title(f"Top {actual_n} Feature Importances - Random Forest", fontsize=14, fontweight='bold')
        
        # FIX: Use range(actual_n) so x-axis matches y-axis data
        plt.bar(range(actual_n), importances[indices], color='steelblue', alpha=0.8)

        # Safe handling of feature names
        if feature_names is not None and len(feature_names) == num_features:
            try:
                labels = [feature_names[i] for i in indices]
                plt.xticks(range(actual_n), labels, rotation=45, ha='right')
            except IndexError:
                # Fallback if indices don't match feature_names list
                plt.xticks(range(actual_n), [f'Feature {i}' for i in indices], rotation=45, ha='right')
        else:
            # Fallback if lengths don't match (e.g. pipeline added/removed features)
            plt.xticks(range(actual_n), [f'Feature {i}' for i in indices], rotation=45, ha='right')

        plt.xlabel('Features', fontsize=12)
        plt.ylabel('Importance', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('rf_feature_importance.png', dpi=300, bbox_inches='tight')
        print("✓ Feature importance plot saved")
        plt.close()


# ============================================================================
# 5. OPTIMIZED XGBOOST
# ============================================================================

class OptimizedXGBoost:
    """XGBoost with efficient training"""

    def __init__(self):
        self.model = None
        self.best_params = None

    def train(self, X_train, y_train, X_val=None, y_val=None, quick_tune=True):
        """Train XGBoost with early stopping"""
        print("\n[5] TRAINING XGBOOST")
        print("-" * 80)

        start_time = time.time()

        # Calculate scale_pos_weight for imbalanced classes (primarily for binary)
        class_counts = np.bincount(y_train)
        scale_pos_weight_val = 1.0
        if len(np.unique(y_train)) == 2: # Binary classification
            # Assuming class 0 is majority, class 1 is minority
            if class_counts[1] > 0:
                scale_pos_weight_val = class_counts[0] / class_counts[1]
            print(f"✓ Calculated scale_pos_weight for binary: {scale_pos_weight_val:.2f}")
        elif len(np.unique(y_train)) > 2:
            print("⚠ Multi-class problem, scale_pos_weight is not directly applicable in XGBoost. Relying on eval_metric.")

        if quick_tune:
            print("✓ Using optimized hyperparameters...")
            # Adjust objective for multi-class
            objective_param = 'multi:softprob' if len(np.unique(y_train)) > 2 else 'binary:logistic'
            eval_metric_param = 'mlogloss' if len(np.unique(y_train)) > 2 else 'logloss'

            xgb_params = {
                'n_estimators': 500,
                'learning_rate': 0.05,
                'max_depth': 7,
                'min_child_weight': 3,
                'gamma': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'reg_alpha': 0.1,
                'reg_lambda': 1.0,
                'random_state': RANDOM_STATE,
                'n_jobs': -1,
                'objective': objective_param,
                'eval_metric': eval_metric_param,
                'use_label_encoder': False # Suppress warning
            }

            if len(np.unique(y_train)) == 2:
                 xgb_params['scale_pos_weight'] = scale_pos_weight_val

            self.model = XGBClassifier(**xgb_params)

            if X_val is not None and y_val is not None:
                self.model.set_params(early_stopping_rounds=50)
                self.model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False
                )
                print(f"✓ Best iteration: {self.model.best_iteration}")
            else:
                self.model.fit(X_train, y_train)

        training_time = time.time() - start_time
        print(f"✓ Training completed in {training_time:.2f}s")

        return self.model

    def evaluate(self, X_test, y_test):
        """Evaluate XGBoost performance"""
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
            'inference_time': inference_time,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }

        try:
            # Use _safe_roc_auc from RandomForest for consistent handling
            metrics['roc_auc'] = OptimizedRandomForest()._safe_roc_auc(y_test, y_pred_proba)
        except Exception as e:
            print(f"Error calculating ROC AUC for XGBoost: {e}")
            metrics['roc_auc'] = None

        print(f"✓ Accuracy:  {metrics['accuracy']:.4f}")
        print(f"✓ Precision: {metrics['precision']:.4f}")
        print(f"✓ Recall:    {metrics['recall']:.4f}")
        print(f"✓ F1-Score:  {metrics['f1_score']:.4f}")
        if metrics['roc_auc'] is not None:
            print(f"✓ ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"✓ Inference: {metrics['inference_time']:.2f} ms/sample")

        return metrics


# ============================================================================
# 6. OPTIMIZED CNN-LSTM WITH ATTENTION
# ============================================================================

class OptimizedCNNLSTM:
    """Enhanced CNN-LSTM with attention mechanism"""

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

        # Reshape for CNN: (batch, features, 1)
        # Assuming each feature is a "timestep" with 1 channel for Conv1D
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
        # The output shape will be (batch, new_timesteps, 2 * units)
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
        x = layers.Dropout(0.3)(x)

        # Attention mechanism
        # Input to attention: (batch, timesteps, features) from Bi-LSTM (e.g., (batch, 10, 256))
        # attention_score: (batch, timesteps, 1)
        attention_score = layers.Dense(1, activation='tanh')(x)
        # attention_weights: (batch, timesteps, 1) after softmax over timesteps
        attention_weights = layers.Softmax(axis=1)(attention_score)
        # Apply attention: (batch, timesteps, features) * (batch, timesteps, 1) -> (batch, timesteps, features)
        context_vector = layers.Multiply()([x, attention_weights])
        # Sum over timesteps to get a single feature vector: (batch, features)
        x = layers.Lambda(lambda xin: tf.reduce_sum(xin, axis=1),
                          output_shape=lambda input_shape: (input_shape[0], input_shape[2]))(context_vector)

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

        # Compile with advanced optimizer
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
        """Train with advanced callbacks"""
        print("\n[6.1] TRAINING CNN-LSTM")
        print("-" * 40)

        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=7,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                'best_cnn_lstm_model.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=0
            )
        ]

        start_time = time.time()

        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
            class_weight=self._compute_class_weights(y_train)
        )

        training_time = time.time() - start_time
        print(f"\n✓ Training completed in {training_time:.2f}s")

        # Plot training history
        self._plot_history()

        return self.history

    def _compute_class_weights(self, y):
        """Compute class weights for imbalanced data"""
        class_counts = np.bincount(y)
        total = len(y)
        # Handle case where a class count is zero to prevent division by zero
        class_weights = {i: total / (len(class_counts) * count)
                        for i, count in enumerate(class_counts) if count > 0}
        # For classes with 0 samples, you might assign a weight of 0 or a very small number
        for i in range(len(class_counts)):
            if i not in class_weights:
                class_weights[i] = 0.001
        return class_weights

    def evaluate(self, X_test, y_test):
        """Evaluate CNN-LSTM performance"""
        print("\n[6.2] EVALUATING CNN-LSTM")
        print("-" * 40)

        start_time = time.time()
        y_pred_proba = self.model.predict(X_test, verbose=0, batch_size=512)
        y_pred = np.argmax(y_pred_proba, axis=1)
        inference_time = (time.time() - start_time) / len(X_test) * 1000

        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'inference_time': inference_time,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }

        try:
            metrics['roc_auc'] = OptimizedRandomForest()._safe_roc_auc(y_test, y_pred_proba)
        except Exception as e:
            print(f"Error calculating ROC AUC for CNN-LSTM: {e}")
            metrics['roc_auc'] = None

        print(f"✓ Accuracy:  {metrics['accuracy']:.4f}")
        print(f"✓ Precision: {metrics['precision']:.4f}")
        print(f"✓ Recall:    {metrics['recall']:.4f}")
        print(f"✓ F1-Score:  {metrics['f1_score']:.4f}")
        if metrics['roc_auc'] is not None:
            print(f"✓ ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"✓ Inference: {metrics['inference_time']:.2f} ms/sample")

        return metrics

    def _plot_history(self):
        """Plot training history"""
        if self.history is None:
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Loss
        axes[0].plot(self.history.history['loss'], label='Train Loss', linewidth=2)
        axes[0].plot(self.history.history['val_loss'], label='Val Loss', linewidth=2)
        axes[0].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].legend(fontsize=10)
        axes[0].grid(alpha=0.3)

        # Accuracy
        axes[1].plot(self.history.history['accuracy'], label='Train Accuracy', linewidth=2)
        axes[1].plot(self.history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
        axes[1].set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy', fontsize=12)
        axes[1].legend(fontsize=10)
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig('cnn_lstm_training_history.png', dpi=300, bbox_inches='tight')
        print("✓ Training history plot saved")
        plt.close()


# ============================================================================
# 7. VISUALIZATION AND REPORTING
# ============================================================================

def plot_confusion_matrix(y_true, y_pred, labels, model_name):
    """Plot detailed confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'})
    plt.title(f'Confusion Matrix - {model_name}', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=13)
    plt.xlabel('Predicted Label', fontsize=13)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    filename = f'confusion_matrix_{model_name.lower().replace(" ", "_").replace("-", "_")}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix saved: {filename}")
    plt.close()


def compare_all_models(results_dict):
    """Comprehensive model comparison"""
    print("\n[7] COMPREHENSIVE MODEL COMPARISON")
    print("=" * 80)

    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results_dict).T

    # Select only numeric columns for comparison
    numeric_cols = ['accuracy', 'precision', 'recall', 'f1_score', 'inference_time']
    if 'roc_auc' in comparison_df.columns:
        numeric_cols.insert(4, 'roc_auc')

    comparison_df_display = comparison_df[numeric_cols]

    print("\n" + "=" * 80)
    print("PERFORMANCE COMPARISON TABLE")
    print("=" * 80)
    print(comparison_df_display.to_string())
    print("=" * 80)

    # Find best model for each metric
    print("\n🏆 BEST MODELS BY METRIC:")
    for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
        best_model = comparison_df_display[metric].idxmax()
        best_score = comparison_df_display[metric].max()
        print(f"   {metric.upper()}: {best_model} ({best_score:.4f})")

    fastest_model = comparison_df_display['inference_time'].idxmin()
    fastest_time = comparison_df_display['inference_time'].min()
    print(f"   FASTEST: {fastest_model} ({fastest_time:.2f} ms/sample)")

    # Visualization
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # 1. Performance metrics bar chart
    ax1 = fig.add_subplot(gs[0, :])
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    x = np.arange(len(comparison_df_display.index))
    width = 0.2

    for i, metric in enumerate(metrics):
        offset = width * (i - 1.5)
        ax1.bar(x + offset, comparison_df_display[metric], width,
               label=metric.capitalize(), alpha=0.8)

    ax1.set_xlabel('Models', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax1.set_title('Model Performance Metrics Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(comparison_df_display.index, fontsize=11)
    ax1.set_ylim([0, 1.1])
    ax1.legend(fontsize=10, loc='lower right')
    ax1.grid(axis='y', alpha=0.3)

    # 2. Inference time
    ax2 = fig.add_subplot(gs[1, 0])
    colors = plt.cm.viridis(np.linspace(0, 1, len(comparison_df_display)))
    ax2.barh(comparison_df_display.index, comparison_df_display['inference_time'],
            color=colors, alpha=0.8)
    ax2.set_xlabel('Time (ms/sample)', fontsize=12, fontweight='bold')
    ax2.set_title('Inference Time Comparison', fontsize=14, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)

    # 3. F1-Score vs Inference Time scatter
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.scatter(comparison_df_display['inference_time'],
               comparison_df_display['f1_score'],
               s=300, alpha=0.6, c=colors)

    for idx, model in enumerate(comparison_df_display.index):
        ax3.annotate(model,
                    (comparison_df_display['inference_time'].iloc[idx],
                     comparison_df_display['f1_score'].iloc[idx]),
                    fontsize=10, ha='center', va='bottom')

    ax3.set_xlabel('Inference Time (ms/sample)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('F1-Score', fontsize=12, fontweight='bold')
    ax3.set_title('F1-Score vs Inference Time Trade-off', fontsize=14, fontweight='bold')
    ax3.grid(alpha=0.3)

    plt.savefig('comprehensive_model_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Comprehensive comparison plots saved")
    plt.close()

    return comparison_df


def plot_roc_curves(models_dict, X_test_dict, y_test, label_encoder):
    """Plot ROC curves for all models"""
    print("\n[7.1] GENERATING ROC CURVES")
    print("-" * 40)

    plt.figure(figsize=(10, 8))

    colors = ['blue', 'red', 'green']

    for idx, (model_name, model_info) in enumerate(models_dict.items()):
        if 'probabilities' in model_info and model_info['probabilities'] is not None:
            y_pred_proba = model_info['probabilities']

            try:
                fpr = dict()
                tpr = dict()
                roc_auc = dict()

                n_classes = y_pred_proba.shape[1]

                # Compute ROC curve for each class
                for i in range(n_classes):
                    y_true_binary = (y_test == i).astype(int)
                    if len(np.unique(y_true_binary)) > 1 and len(np.unique(y_pred_proba[:, i])) > 1:
                        fpr[i], tpr[i], _ = roc_curve(y_true_binary, y_pred_proba[:, i])
                        roc_auc[i] = auc(fpr[i], tpr[i])
                    else:
                        print(f"⚠ Skipping ROC curve for {model_name} class {label_encoder.classes_[i]} due to single class or constant predictions.")
                        roc_auc[i] = np.nan

                # Compute macro-average ROC curve
                valid_fprs = [fpr[i] for i in range(n_classes) if not np.isnan(roc_auc.get(i, np.nan))]
                valid_tprs = [tpr[i] for i in range(n_classes) if not np.isnan(roc_auc.get(i, np.nan))]
                valid_n_classes = len(valid_fprs)

                if valid_n_classes > 0:
                    all_fpr = np.unique(np.concatenate(valid_fprs))
                    mean_tpr = np.zeros_like(all_fpr)
                    for i in range(valid_n_classes):
                        mean_tpr += np.interp(all_fpr, valid_fprs[i], valid_tprs[i])
                    mean_tpr /= valid_n_classes

                    mean_auc = auc(all_fpr, mean_tpr)

                    plt.plot(all_fpr, mean_tpr,
                            color=colors[idx % len(colors)],
                            lw=2, label=f'{model_name} (AUC = {mean_auc:.3f})')
                else:
                    print(f"⚠ Could not generate macro-average ROC curve for {model_name} (no valid classes).")

            except Exception as e:
                print(f"⚠ Could not generate ROC curve for {model_name}: {e}")

    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    plt.title('ROC Curves - All Models (Macro-Average)', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curves_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ ROC curves saved")
    plt.close()


def generate_classification_report(y_true, y_pred, label_names, model_name):
    """Generate and save detailed classification report"""
    unique_labels_true = np.unique(y_true)
    unique_labels_pred = np.unique(y_pred)
    all_unique_labels = np.unique(np.concatenate((unique_labels_true, unique_labels_pred)))

    report_target_names = [str(label_names[i]) for i in all_unique_labels]

    report = classification_report(y_true, y_pred, target_names=report_target_names, digits=4, zero_division=0)

    print(f"\n{'=' * 80}")
    print(f"CLASSIFICATION REPORT - {model_name}")
    print(f"{'=' * 80}")
    print(report)

    # Save to file
    with open(f'classification_report_{model_name.lower().replace(" ", "_")}.txt', 'w') as f:
        f.write(f"Classification Report - {model_name}\n")
        f.write(f"{'=' * 80}\n")
        f.write(report)

    print(f"✓ Report saved for {model_name}")


# ============================================================================
# 8. MAIN EXECUTION PIPELINE (OPTIMIZED & NO DATA LEAKAGE)
# ============================================================================

def main():
    """Optimized main execution pipeline with no data leakage"""

    # Configuration
    DATASET_PATH = 'wustl-ehms-2020_with_attacks_categories.csv'
    USE_SMOTE = True
    QUICK_TUNE = True  # Set to False for thorough hyperparameter tuning

    print("\n" + "=" * 80)
    print("STARTING OPTIMIZED TRAINING PIPELINE")
    print("=" * 80)

    try:
        # STEP 1: Load data
        df = load_and_prepare_data(DATASET_PATH)

        # STEP 2: Split data BEFORE any preprocessing (critical!)
        X_train, X_val, X_test, y_train, y_val, y_test, label_encoder = \
            initial_data_split(df, target_col='label')

        feature_names = X_train.columns.tolist()

        # STEP 3: Create and fit preprocessing pipeline on training data only
        preprocessing_pipeline = create_preprocessing_pipeline(
            feature_names=feature_names,
            use_feature_selection=False
        )

        print("\n✓ Fitting preprocessing pipeline on training data...")
        X_train_processed = preprocessing_pipeline.fit_transform(X_train, y_train)

        print("✓ Transforming validation and test data...")
        X_val_processed = preprocessing_pipeline.transform(X_val)
        X_test_processed = preprocessing_pipeline.transform(X_test)

        print(f"✓ Processed shapes - Train: {X_train_processed.shape}, "
              f"Val: {X_val_processed.shape}, Test: {X_test_processed.shape}")

        # STEP 4: Handle class imbalance with SMOTE (on training data only)
        if USE_SMOTE:
            print("\n[3.1] APPLYING SMOTE TO TRAINING DATA")
            print("-" * 40)

            print(f"✓ Before SMOTE: {X_train_processed.shape[0]:,} samples")
            print(f"   Class distribution: {dict(Counter(y_train))}")

            min_class_count = min(Counter(y_train).values())
            smote_k_neighbors = min(5, min_class_count - 1) if min_class_count > 1 else 1

            if smote_k_neighbors <= 0:
                print("⚠ Not enough samples in minority class for BorderlineSMOTE, skipping SMOTE.")
                X_train_balanced = X_train_processed
                y_train_balanced = y_train
            else:
                smote = BorderlineSMOTE(random_state=RANDOM_STATE, k_neighbors=smote_k_neighbors)
                X_train_balanced, y_train_balanced = smote.fit_resample(
                    X_train_processed, y_train
                )

                print(f"✓ After SMOTE: {X_train_balanced.shape[0]:,} samples")
                print(f"   Class distribution: {dict(Counter(y_train_balanced))}")
        else:
            X_train_balanced = X_train_processed
            y_train_balanced = y_train

        # STEP 5: Train Random Forest
        rf_model = OptimizedRandomForest()
        rf_model.train(X_train_balanced, y_train_balanced, quick_tune=QUICK_TUNE)
        rf_results = rf_model.evaluate(X_test_processed, y_test)
        rf_model.get_feature_importance(feature_names=feature_names, top_n=20)

        # STEP 6: Train XGBoost
        xgb_model = OptimizedXGBoost()
        xgb_model.train(X_train_balanced, y_train_balanced,
                       X_val_processed, y_val, quick_tune=QUICK_TUNE)
        xgb_results = xgb_model.evaluate(X_test_processed, y_test)

        # STEP 7: Train CNN-LSTM
        cnn_lstm = OptimizedCNNLSTM(
            input_shape=X_train_balanced.shape[1],
            num_classes=len(np.unique(y_train))
        )
        cnn_lstm.build_model()
        cnn_lstm.train(X_train_balanced, y_train_balanced,
                      X_val_processed, y_val,
                      epochs=100, batch_size=256)
        cnn_results = cnn_lstm.evaluate(X_test_processed, y_test)

        # STEP 8: Compare all models
        all_results = {
            'Random Forest': rf_results,
            'XGBoost': xgb_results,
            'CNN-LSTM': cnn_results
        }

        comparison_df = compare_all_models(all_results)

        # STEP 9: Generate visualizations and reports
        label_names = label_encoder.classes_

        for model_name, results in all_results.items():
            plot_confusion_matrix(y_test, results['predictions'],
                                label_names, model_name)
            generate_classification_report(y_test, results['predictions'],
                                          label_names, model_name)

        plot_roc_curves(all_results, {'test': X_test_processed},
                       y_test, label_encoder)

        # STEP 10: Save models and preprocessing pipeline
        print("\n[8] SAVING MODELS AND PIPELINE")
        print("=" * 80)

        joblib.dump(preprocessing_pipeline, 'preprocessor.pkl')
        joblib.dump(rf_model.model, 'random_forest_model.pkl')
        joblib.dump(xgb_model.model, 'xgboost_model.pkl')
        cnn_lstm.model.save('cnn_lstm_model.h5')
        joblib.dump(label_encoder, 'label_encoder.pkl')

        print("✓ All models saved successfully:")
        print("   - preprocessor.pkl")
        print("   - random_forest_model.pkl")
        print("   - xgboost_model.pkl")
        print("   - cnn_lstm_model.h5")
        print("   - label_encoder.pkl")

        # FINAL SUMMARY
        print("\n" + "=" * 80)
        print("🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 80)

        print("\n📊 FINAL RESULTS SUMMARY:")
        print("-" * 80)
        best_model = comparison_df['f1_score'].idxmax()
        best_f1 = comparison_df.loc[best_model, 'f1_score']
        print(f"🏆 Best Overall Model: {best_model}")
        print(f"   F1-Score: {best_f1:.4f}")
        print(f"   Accuracy: {comparison_df.loc[best_model, 'accuracy']:.4f}")
        print(f"   Inference Time: {comparison_df.loc[best_model, 'inference_time']:.2f} ms/sample")

        print("\n✅ All visualizations and reports generated")
        print("✅ Models ready for deployment")
        print("=" * 80)

    except FileNotFoundError:
        print(f"\n❌ ERROR: Dataset file '{DATASET_PATH}' not found!")
        print("Please ensure you have the dataset and update DATASET_PATH")

    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()