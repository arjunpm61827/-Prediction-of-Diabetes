"""
Diabetes Prediction Project
Main package initialization
"""

__version__ = "1.0.0"
__author__ = "Arjun"
__description__ = "Machine Learning model for diabetes prediction using SVM and SMOTE"

from . import data_processing
from . import model
from . import utils

__all__ = ['data_processing', 'model', 'utils']
