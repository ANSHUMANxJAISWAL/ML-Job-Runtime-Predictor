import joblib
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any, Optional
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split
from app.data.feature_engineering import engineer_features

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.one_hot_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        self.ordinal_encoder = OrdinalEncoder(
            handle_unknown='use_encoded_value', 
            unknown_value=-1
        )
        
        # Imputation values
        self.medians = {}
        self.modes = {}
        self.historical_means = {}
        
        # Column definitions
        self.numerical_cols = [
            'cpu_request', 'memory_request', 'num_tasks', 'priority',
            'log_cpu_request', 'log_memory_request', 'cpu_memory_ratio', 
            'resource_intensity', 'log_num_tasks', 'task_complexity_score',
            'priority_resource_interaction', 'hour_sin', 'hour_cos', 
            'rolling_avg_runtime_by_jobtype'
        ]
        self.categorical_ohe_cols = ['job_type', 'priority_tier', 'cpu_efficiency_class']
        self.categorical_ord_cols = ['scheduling_class']
        
        self.feature_names: List[str] = []

    def clean_and_impute(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """
        Caps extreme values and imputes missing variables.
        """
        cleaned = df.copy()
        
        # 1. Cap extreme values
        if 'cpu_request' in cleaned.columns:
            cleaned['cpu_request'] = np.minimum(cleaned['cpu_request'], 96.0)
        if 'memory_request' in cleaned.columns:
            cleaned['memory_request'] = np.minimum(cleaned['memory_request'], 512.0)
            
        # 2. Imputation
        num_cols_to_check = ['cpu_request', 'memory_request', 'num_tasks', 'priority', 'time_of_day_hour', 'day_of_week']
        cat_cols_to_check = ['job_type', 'scheduling_class']
        
        for col in num_cols_to_check:
            if col in cleaned.columns:
                if is_training:
                    median_val = float(cleaned[col].median())
                    self.medians[col] = median_val
                cleaned[col] = cleaned[col].fillna(self.medians.get(col, 0.0))
                
        for col in cat_cols_to_check:
            if col in cleaned.columns:
                if is_training:
                    mode_val = cleaned[col].mode().iloc[0] if not cleaned[col].mode().empty else "batch" if col == 'job_type' else 0
                    self.modes[col] = mode_val
                cleaned[col] = cleaned[col].fillna(self.modes.get(col, "batch" if col == 'job_type' else 0))
                
        return cleaned

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Fits preprocessing pipelines on training dataframe and returns features matrix.
        
        Returns:
            X_processed: numpy array of features
            y: targets (log_runtime)
            feature_names: List of all column names in X_processed
        """
        # Remove outliers using IQR method (keep within Q1 - 3*IQR to Q3 + 3*IQR)
        # Note: we only do this during training/fit time
        y_raw = df['actual_runtime'].values
        q25, q75 = np.percentile(y_raw, 25), np.percentile(y_raw, 75)
        iqr = q75 - q25
        lower_bound = q25 - 3 * iqr
        upper_bound = q75 + 3 * iqr
        
        # Filter dataframe
        mask = (df['actual_runtime'] >= lower_bound) & (df['actual_runtime'] <= upper_bound)
        filtered_df = df[mask].reset_index(drop=True)
        
        # 1. Clean & Impute
        cleaned_df = self.clean_and_impute(filtered_df, is_training=True)
        
        # 2. Engineer features
        engineered_df, hist_means = engineer_features(cleaned_df, is_training=True)
        self.historical_means = hist_means
        
        # 3. Fit categorical encoders
        self.ordinal_encoder.fit(engineered_df[self.categorical_ord_cols])
        self.one_hot_encoder.fit(engineered_df[self.categorical_ohe_cols])
        
        # 4. Transform features
        X_num = engineered_df[self.numerical_cols].values
        X_ord = self.ordinal_encoder.transform(engineered_df[self.categorical_ord_cols])
        X_ohe = self.one_hot_encoder.transform(engineered_df[self.categorical_ohe_cols])
        
        # Scale numerical features and ordinal classes
        X_to_scale = np.hstack([X_num, X_ord])
        X_scaled = self.scaler.fit_transform(X_to_scale)
        
        # Combine scaled continuous/ordinal variables and raw OHE indicators
        X_processed = np.hstack([X_scaled, X_ohe])
        
        # Compute feature names list
        ohe_feature_names = list(self.one_hot_encoder.get_feature_names_out(self.categorical_ohe_cols))
        self.feature_names = self.numerical_cols + self.categorical_ord_cols + ohe_feature_names
        
        y = filtered_df['log_runtime'].values
        return X_processed, y, self.feature_names

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transforms test/inference data.
        """
        cleaned_df = self.clean_and_impute(df, is_training=False)
        engineered_df, _ = engineer_features(
            cleaned_df, 
            is_training=False, 
            historical_means=self.historical_means
        )
        
        # Handle cases where scheduling_class might be missing or out of bounds
        X_num = engineered_df[self.numerical_cols].values
        X_ord = self.ordinal_encoder.transform(engineered_df[self.categorical_ord_cols])
        X_ohe = self.one_hot_encoder.transform(engineered_df[self.categorical_ohe_cols])
        
        # Scale
        X_to_scale = np.hstack([X_num, X_ord])
        X_scaled = self.scaler.transform(X_to_scale)
        
        X_processed = np.hstack([X_scaled, X_ohe])
        return X_processed


def prepare_datasets(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, DataPreprocessor, List[str]
]:
    """
    Splits data into train and test sets, stratified by priority_tier,
    and preprocesses them.
    """
    # Create priority_tier for stratification
    def map_priority_tier(p):
        if p <= 2: return "critical"
        elif p <= 5: return "high"
        elif p <= 8: return "normal"
        else: return "best_effort"
    
    df_split = df.copy()
    df_split['stratify_col'] = df_split['priority'].apply(map_priority_tier)
    
    train_df, test_df = train_test_split(
        df_split, 
        test_size=test_size, 
        random_state=random_state,
        stratify=df_split['stratify_col']
    )
    
    # Drop stratify column to avoid issues
    train_df = train_df.drop(columns=['stratify_col'])
    test_df = test_df.drop(columns=['stratify_col'])
    
    preprocessor = DataPreprocessor()
    
    # Fit and transform training data
    X_train, y_train, feature_names = preprocessor.fit_transform(train_df)
    
    # Transform test data
    X_test = preprocessor.transform(test_df)
    y_test = test_df['log_runtime'].values
    
    return X_train, X_test, y_train, y_test, preprocessor, feature_names
