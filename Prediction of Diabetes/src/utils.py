"""
Utility Functions Module
Helper functions for visualization and analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_class_distribution(data: pd.DataFrame, title: str = "Class Distribution"):
    """
    Plot class distribution of the target variable.
    
    Args:
        data (pd.DataFrame): Dataset with 'Outcome' column
        title (str): Plot title
    """
    plt.figure(figsize=(8, 5))
    class_counts = data['Outcome'].value_counts()
    sns.countplot(data=data, x='Outcome', palette='Set1')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Outcome (0: Non-Diabetic, 1: Diabetic)', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.xticks([0, 1], ['Non-Diabetic (0)', 'Diabetic (1)'])
    
    # Add count labels
    for i, v in enumerate(class_counts):
        plt.text(i, v + 5, str(v), ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.show()


def plot_correlation_heatmap(data: pd.DataFrame, title: str = "Correlation Matrix"):
    """
    Plot correlation heatmap of features.
    
    Args:
        data (pd.DataFrame): Dataset
        title (str): Plot title
    """
    plt.figure(figsize=(10, 8))
    correlation_matrix = data.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f',
                square=True, linewidths=1, cbar_kws={'label': 'Correlation'})
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def plot_feature_importance(data: pd.DataFrame, title: str = "Feature Importance"):
    """
    Plot feature correlation with target variable.
    
    Args:
        data (pd.DataFrame): Dataset with 'Outcome' column
        title (str): Plot title
    """
    correlation_with_outcome = data.corr()['Outcome'].drop('Outcome').sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    colors = ['green' if x > 0 else 'red' for x in correlation_with_outcome.values]
    plt.barh(range(len(correlation_with_outcome)), correlation_with_outcome.values, color=colors)
    plt.yticks(range(len(correlation_with_outcome)), correlation_with_outcome.index)
    plt.xlabel('Correlation with Outcome', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    plt.tight_layout()
    plt.show()
    
    return correlation_with_outcome


def plot_confusion_matrix(cm: np.ndarray, title: str = "Confusion Matrix"):
    """
    Plot confusion matrix.
    
    Args:
        cm (np.ndarray): Confusion matrix from sklearn
        title (str): Plot title
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Non-Diabetic', 'Diabetic'],
                yticklabels=['Non-Diabetic', 'Diabetic'])
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.show()


def print_summary_statistics(data: pd.DataFrame):
    """
    Print comprehensive summary statistics.
    
    Args:
        data (pd.DataFrame): Dataset
    """
    print("\n" + "="*70)
    print("DATASET SUMMARY STATISTICS")
    print("="*70)
    
    print(f"\n📊 Dataset Shape: {data.shape[0]} rows × {data.shape[1]} columns")
    
    print(f"\n📋 Data Types:")
    for col, dtype in data.dtypes.items():
        print(f"  • {col}: {dtype}")
    
    print(f"\n📈 Numeric Summary:")
    print(data.describe().round(2))
    
    print(f"\n🎯 Target Distribution:")
    class_dist = data['Outcome'].value_counts()
    for cls, count in class_dist.items():
        pct = count / len(data) * 100
        label = "Non-Diabetic" if cls == 0 else "Diabetic"
        print(f"  • {label} ({cls}): {count} ({pct:.1f}%)")


def get_top_features(data: pd.DataFrame, top_n: int = 5) -> pd.Series:
    """
    Get top N features by correlation with target.
    
    Args:
        data (pd.DataFrame): Dataset
        top_n (int): Number of top features to return
        
    Returns:
        pd.Series: Top features with correlation values
    """
    correlation_with_outcome = data.corr()['Outcome'].drop('Outcome').sort_values(ascending=False)
    return correlation_with_outcome.head(top_n)


def compare_before_after_smote(original_y: np.ndarray, balanced_y: np.ndarray):
    """
    Print comparison of class distribution before and after SMOTE.
    
    Args:
        original_y (np.ndarray): Original target labels
        balanced_y (np.ndarray): SMOTE-balanced target labels
    """
    print("\n" + "="*70)
    print("SMOTE IMPACT ANALYSIS")
    print("="*70)
    
    print(f"\n📊 BEFORE SMOTE:")
    print(f"  • Total Samples: {len(original_y)}")
    print(f"  • Non-Diabetic (0): {(original_y == 0).sum()} ({(original_y == 0).sum()/len(original_y)*100:.1f}%)")
    print(f"  • Diabetic (1): {(original_y == 1).sum()} ({(original_y == 1).sum()/len(original_y)*100:.1f}%)")
    print(f"  • Imbalance Ratio: 1:{(original_y == 0).sum() / (original_y == 1).sum():.2f}")
    
    print(f"\n📊 AFTER SMOTE:")
    print(f"  • Total Samples: {len(balanced_y)}")
    print(f"  • Non-Diabetic (0): {(balanced_y == 0).sum()} ({(balanced_y == 0).sum()/len(balanced_y)*100:.1f}%)")
    print(f"  • Diabetic (1): {(balanced_y == 1).sum()} ({(balanced_y == 1).sum()/len(balanced_y)*100:.1f}%)")
    print(f"  • Imbalance Ratio: 1:{(balanced_y == 0).sum() / (balanced_y == 1).sum():.2f}")
    
    synthetic_samples = len(balanced_y) - len(original_y)
    print(f"\n✓ Synthetic Samples Generated: {synthetic_samples}")


if __name__ == "__main__":
    print("Utility module loaded successfully!")
