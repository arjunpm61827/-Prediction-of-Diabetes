"""
Data Processing Module
Handles data loading, preprocessing, and SMOTE application
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load diabetes dataset from CSV file.
    
    Args:
        file_path (str): Path to the diabetes.csv file
        
    Returns:
        pd.DataFrame: Loaded dataset
        
    Raises:
        FileNotFoundError: If the file doesn't exist
    """
    try:
        data = pd.read_csv(file_path)
        print(f"✓ Dataset loaded successfully: {data.shape[0]} rows, {data.shape[1]} columns")
        return data
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found at {file_path}")


def check_data_quality(data: pd.DataFrame) -> dict:
    """
    Check data quality metrics.
    
    Args:
        data (pd.DataFrame): Input dataset
        
    Returns:
        dict: Quality metrics including missing values, duplicates, and data types
    """
    quality_report = {
        'total_rows': len(data),
        'total_columns': len(data.columns),
        'missing_values': data.isnull().sum().sum(),
        'duplicate_rows': data.duplicated().sum(),
        'data_types': data.dtypes.to_dict()
    }
    
    print("\n📊 DATA QUALITY REPORT:")
    print(f"  • Total Rows: {quality_report['total_rows']}")
    print(f"  • Total Columns: {quality_report['total_columns']}")
    print(f"  • Missing Values: {quality_report['missing_values']}")
    print(f"  • Duplicate Rows: {quality_report['duplicate_rows']}")
    
    return quality_report


def apply_smote(X: np.ndarray, y: np.ndarray, random_state: int = 42) -> tuple:
    """
    Apply SMOTE to balance the dataset.
    
    Args:
        X (np.ndarray): Feature matrix
        y (np.ndarray): Target vector
        random_state (int): Random seed for reproducibility
        
    Returns:
        tuple: (X_balanced, y_balanced) - Balanced features and target
    """
    smote = SMOTE(random_state=random_state)
    X_balanced, y_balanced = smote.fit_resample(X, y)
    
    print(f"\n✓ SMOTE Applied Successfully!")
    print(f"  • Original dataset size: {len(y)}")
    print(f"  • Balanced dataset size: {len(y_balanced)}")
    print(f"  • Synthetic samples generated: {len(y_balanced) - len(y)}")
    
    return X_balanced, y_balanced


def scale_features(X_train: np.ndarray, X_test: np.ndarray) -> tuple:
    """
    Standardize features using StandardScaler.
    
    Args:
        X_train (np.ndarray): Training features
        X_test (np.ndarray): Testing features
        
    Returns:
        tuple: (X_train_scaled, X_test_scaled) - Scaled features
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\n✓ Features Scaled Successfully!")
    print(f"  • Mean: {X_train_scaled.mean():.6f}")
    print(f"  • Std Dev: {X_train_scaled.std():.6f}")
    
    return X_train_scaled, X_test_scaled


def prepare_data(file_path: str, test_size: float = 0.2, random_state: int = 42,
                 use_smote: bool = True) -> tuple:
    """
    Complete data preparation pipeline.
    
    Args:
        file_path (str): Path to the dataset
        test_size (float): Test set proportion (0-1)
        random_state (int): Random seed for reproducibility
        use_smote (bool): Whether to apply SMOTE
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler) - Prepared datasets
    """
    # Load data
    data = load_data(file_path)
    
    # Check quality
    check_data_quality(data)
    
    # Separate features and target
    X = data.drop('Outcome', axis=1)
    y = data['Outcome']
    
    print(f"\n📊 CLASS DISTRIBUTION (Before SMOTE):")
    print(f"  • Non-Diabetic (0): {(y == 0).sum()} ({(y == 0).sum() / len(y) * 100:.1f}%)")
    print(f"  • Diabetic (1): {(y == 1).sum()} ({(y == 1).sum() / len(y) * 100:.1f}%)")
    
    # Apply SMOTE
    if use_smote:
        X, y = apply_smote(X.values, y.values, random_state)
        print(f"\n📊 CLASS DISTRIBUTION (After SMOTE):")
        print(f"  • Non-Diabetic (0): {(y == 0).sum()} ({(y == 0).sum() / len(y) * 100:.1f}%)")
        print(f"  • Diabetic (1): {(y == 1).sum()} ({(y == 1).sum() / len(y) * 100:.1f}%)")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"\n✓ Data Split Complete!")
    print(f"  • Training set: {len(X_train)} samples")
    print(f"  • Test set: {len(X_test)} samples")
    
    # Scale features
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == "__main__":
    # Example usage
    X_train, X_test, y_train, y_test = prepare_data('data/diabetes.csv')
    print("\n✅ Data preparation complete!")
