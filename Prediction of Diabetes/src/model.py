"""
Model Module
Handles model training, evaluation, and predictions
"""

import numpy as np
from sklearn import svm
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score, roc_curve)
import warnings
warnings.filterwarnings('ignore')


class DiabetesPredictionModel:
    """
    Support Vector Machine model for diabetes prediction.
    """
    
    def __init__(self, kernel: str = 'linear', C: float = 1.0, random_state: int = 42):
        """
        Initialize SVM classifier.
        
        Args:
            kernel (str): Kernel type ('linear', 'rbf', 'poly')
            C (float): Regularization parameter
            random_state (int): Random seed
        """
        self.kernel = kernel
        self.C = C
        self.random_state = random_state
        self.model = svm.SVC(kernel=kernel, C=C, random_state=random_state, probability=True)
        self.trained = False
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> dict:
        """
        Train the SVM model.
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            
        Returns:
            dict: Training results including training accuracy
        """
        print(f"\n🤖 Training SVM Model...")
        print(f"  • Kernel: {self.kernel}")
        print(f"  • C (Regularization): {self.C}")
        
        self.model.fit(X_train, y_train)
        self.trained = True
        
        # Calculate training accuracy
        train_pred = self.model.predict(X_train)
        train_accuracy = accuracy_score(y_train, train_pred)
        
        print(f"✓ Model trained successfully!")
        print(f"  • Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
        
        return {'training_accuracy': train_accuracy}
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model on test set.
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
            
        Returns:
            dict: Evaluation metrics
        """
        if not self.trained:
            raise ValueError("Model must be trained before evaluation")
        
        print(f"\n📊 Evaluating Model on Test Set...")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc_roc = roc_auc_score(y_test, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'specificity': specificity,
            'auc_roc': auc_roc,
            'confusion_matrix': cm,
            'tp': tp,
            'tn': tn,
            'fp': fp,
            'fn': fn
        }
        
        # Print results
        print(f"\n✓ Evaluation Complete!")
        print(f"\n📈 METRICS:")
        print(f"  • Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  • Precision: {precision:.4f}")
        print(f"  • Recall (Sensitivity): {recall:.4f}")
        print(f"  • Specificity: {specificity:.4f}")
        print(f"  • F1-Score: {f1:.4f}")
        print(f"  • AUC-ROC: {auc_roc:.4f}")
        
        print(f"\n📊 CONFUSION MATRIX:")
        print(f"  • True Positives: {tp}")
        print(f"  • True Negatives: {tn}")
        print(f"  • False Positives: {fp}")
        print(f"  • False Negatives: {fn}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X (np.ndarray): Features for prediction
            
        Returns:
            np.ndarray: Predicted labels (0 or 1)
        """
        if not self.trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X (np.ndarray): Features for prediction
            
        Returns:
            np.ndarray: Probability of each class
        """
        if not self.trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict_proba(X)


def train_and_evaluate(X_train: np.ndarray, X_test: np.ndarray,
                       y_train: np.ndarray, y_test: np.ndarray,
                       kernel: str = 'linear') -> tuple:
    """
    Complete training and evaluation pipeline.
    
    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training labels
        y_test: Test labels
        kernel: SVM kernel type
        
    Returns:
        tuple: (model, metrics) - Trained model and evaluation metrics
    """
    # Create and train model
    model = DiabetesPredictionModel(kernel=kernel)
    model.train(X_train, y_train)
    
    # Evaluate
    metrics = model.evaluate(X_test, y_test)
    
    return model, metrics


if __name__ == "__main__":
    print("Model module loaded successfully!")
