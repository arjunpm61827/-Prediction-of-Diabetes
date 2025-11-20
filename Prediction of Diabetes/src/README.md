# Source Code (src) Module

This folder contains the core Python modules for the Diabetes Prediction project.

## 📚 Module Structure

```
src/
├── __init__.py                  # Package initialization
├── data_processing.py           # Data loading and preprocessing
├── model.py                     # Model training and evaluation
├── utils.py                     # Utility functions and visualization
└── README.md                    # This file
```

## 📋 Modules Description

### 1. `__init__.py`
Package initialization file that imports all modules.

```python
from src import data_processing, model, utils
```

### 2. `data_processing.py`
Handles all data-related operations:
- **`load_data(file_path)`** - Load CSV dataset
- **`check_data_quality(data)`** - Check for missing values, duplicates, data types
- **`apply_smote(X, y)`** - Apply SMOTE for class balancing
- **`scale_features(X_train, X_test)`** - Standardize features using StandardScaler
- **`prepare_data(file_path, ...)`** - Complete data preparation pipeline

#### Example Usage:
```python
from src.data_processing import prepare_data

X_train, X_test, y_train, y_test = prepare_data('data/diabetes.csv')
```

### 3. `model.py`
Machine learning model implementation:
- **`DiabetesPredictionModel`** - SVM classifier class
  - `train(X_train, y_train)` - Train the model
  - `evaluate(X_test, y_test)` - Evaluate on test set
  - `predict(X)` - Make predictions
  - `predict_proba(X)` - Get prediction probabilities

- **`train_and_evaluate(...)`** - Complete training and evaluation pipeline

#### Example Usage:
```python
from src.model import DiabetesPredictionModel

model = DiabetesPredictionModel(kernel='linear')
model.train(X_train, y_train)
metrics = model.evaluate(X_test, y_test)

predictions = model.predict(X_test)
```

### 4. `utils.py`
Utility functions for visualization and analysis:
- **`plot_class_distribution(data)`** - Visualize class distribution
- **`plot_correlation_heatmap(data)`** - Show feature correlations
- **`plot_feature_importance(data)`** - Plot feature importance
- **`plot_confusion_matrix(cm)`** - Visualize confusion matrix
- **`print_summary_statistics(data)`** - Print data summary
- **`get_top_features(data, top_n)`** - Get top N features
- **`compare_before_after_smote(...)`** - Compare SMOTE impact

#### Example Usage:
```python
from src.utils import plot_class_distribution, plot_feature_importance

plot_class_distribution(diabetes_dataset)
feature_corr = plot_feature_importance(diabetes_dataset)
```

## 🚀 Complete Workflow Example

```python
from src.data_processing import prepare_data
from src.model import train_and_evaluate
from src.utils import plot_confusion_matrix, print_summary_statistics

# Step 1: Prepare data
X_train, X_test, y_train, y_test = prepare_data('data/diabetes.csv')

# Step 2: Train and evaluate model
model, metrics = train_and_evaluate(X_train, X_test, y_train, y_test)

# Step 3: Visualize results
plot_confusion_matrix(metrics['confusion_matrix'])

# Step 4: Make predictions
predictions = model.predict(X_test)
```

## 📦 Installation

These modules require the following packages:
- pandas
- numpy
- scikit-learn
- imbalanced-learn
- matplotlib
- seaborn

Install via:
```bash
pip install -r requirements.txt
```

## 🔧 Configuration

### StandardScaler Parameters
- Mean: 0
- Standard Deviation: 1

### SMOTE Parameters
- k_neighbors: 5 (default)
- random_state: 42 (for reproducibility)

### SVM Parameters
- kernel: 'linear' (default)
- C: 1.0 (default)
- probability: True (for predict_proba)

### Train-Test Split
- test_size: 0.2 (20%)
- random_state: 42
- stratify: True (maintains class distribution)

## 📊 Features

All features are numeric:
1. Pregnancies
2. Glucose
3. BloodPressure
4. SkinThickness
5. Insulin
6. BMI
7. DiabetesPedigreeFunction
8. Age

Target: Outcome (0: Non-Diabetic, 1: Diabetic)

## 🎯 Performance Metrics

The model provides:
- **Accuracy** - Overall correctness
- **Precision** - True positives among predicted positives
- **Recall** - True positives among actual positives
- **F1-Score** - Harmonic mean of precision and recall
- **Specificity** - True negatives rate
- **AUC-ROC** - Area under ROC curve
- **Confusion Matrix** - TP, TN, FP, FN breakdown

## 📝 Notes

- All data is normalized using StandardScaler
- SMOTE is applied to handle class imbalance
- Model uses linear SVM kernel for interpretability
- Random state is fixed for reproducibility

## 🔗 Related Files

- Jupyter Notebooks: `notebooks/`
- Documentation: `docs/`
- Data: `data/`
- Results: `results/`

---

**Version:** 1.0  
**Last Updated:** November 2024
