# Diabetes Prediction Using Machine Learning

A comprehensive machine learning project for predicting diabetes using the PIMA Indian Diabetes Dataset. This project includes data analysis, visualization, class imbalance handling with SMOTE, and predictive modeling using SVM.

## 🎯 Project Overview

This project aims to build a machine learning model that accurately predicts whether a patient has diabetes based on medical measurements. The dataset is highly imbalanced (65% non-diabetic vs 35% diabetic), which is addressed using SMOTE (Synthetic Minority Over-sampling Technique).

**Key Features:**
- Comprehensive exploratory data analysis (EDA)
- Data quality assessment
- Class imbalance handling with SMOTE
- Feature correlation analysis
- Multiple visualization techniques
- SVM-based classification model
- Model evaluation metrics

## 📊 Dataset

**Source:** PIMA Indian Diabetes Dataset  
**Total Samples:** 768 patients  
**Features:** 8 medical measurements + 1 outcome variable  
**Target Variable:** Diabetes (0: Non-Diabetic, 1: Diabetic)

### Features Description

| Feature | Description |
|---------|-------------|
| Pregnancies | Number of times pregnant |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-Hour serum insulin (mu U/ml) |
| BMI | Body mass index (kg/m²) |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age in years |
| Outcome | Target variable (0 or 1) |

## 🔍 Key Findings

### Class Distribution
- **Non-Diabetic (0):** 500 cases (65%)
- **Diabetic (1):** 268 cases (35%)
- **Imbalance Ratio:** 1.86:1

### Top Predictive Features (Correlation with Outcome)
1. **Glucose:** 0.4666 ⭐⭐⭐ (Strongest predictor)
2. **BMI:** 0.2927 ⭐⭐
3. **Age:** 0.2384 ⭐
4. **Pregnancies:** 0.2219
5. **DiabetesPedigreeFunction:** 0.1738

### SMOTE Impact
- **Before SMOTE:** 768 samples (imbalanced)
- **After SMOTE:** 1,036 samples (perfectly balanced - 50% each class)
- **Synthetic Samples Generated:** 268

## 📁 Project Structure

```
Diabetes-Prediction/
│
├── README.md                    # Project documentation
├── LICENSE                      # MIT License
├── .gitignore                   # Git ignore file
├── requirements.txt             # Python dependencies
├── CONTRIBUTING.md              # Contribution guidelines
│
├── data/
│   ├── diabetes.csv            # Original dataset
│   └── diabetes_balanced.csv    # SMOTE-balanced dataset
│
├── notebooks/
│   ├── 01_Diabetes_Prediction.ipynb              # Main prediction model
│   ├── 02_Diabetes_Visualization.ipynb            # Data visualization
│   └── 03_SMOTE_Diabetes_Analysis_with_SMOTE.ipynb # SMOTE analysis
│
├── src/
│   ├── __init__.py
│   ├── data_processing.py       # Data loading and preprocessing
│   ├── feature_engineering.py   # Feature creation and transformation
│   ├── model.py                 # Model training and evaluation
│   └── utils.py                 # Utility functions
│
├── docs/
│   ├── METHODOLOGY.md           # Detailed methodology
│   ├── TROUBLESHOOTING.md       # Common issues and solutions
│   └── README.md                # Documentation index
│
└── results/
    ├── REPORT.md                # Executive report & conclusions
    ├── RESULTS.md               # Detailed technical metrics
    ├── model_performance.txt    # Model metrics and accuracy
    └── plots/                   # Generated visualizations
```

## 🚀 Getting Started

### Prerequisites
- Python 3.7+
- pip or conda
- Jupyter Notebook (optional, for running notebooks)

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/Diabetes-Prediction.git
cd Diabetes-Prediction
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Download the dataset:**
Place `diabetes.csv` in the `data/` folder

## 📖 Usage

### Running Jupyter Notebooks

1. **Start Jupyter:**
```bash
jupyter notebook
```

2. **Navigate to the notebooks folder and run in this order:**
   - `01_Diabetes_Prediction.ipynb` - Main prediction model
   - `02_Diabetes_Visualization.ipynb` - Data exploration and visualization
   - `03_SMOTE_Diabetes_Analysis_with_SMOTE.ipynb` - SMOTE analysis

### Using the Python Modules

```python
from src.data_processing import load_and_preprocess_data
from src.model import train_svm_model, evaluate_model

# Load and preprocess data
X_train, X_test, Y_train, Y_test = load_and_preprocess_data('data/diabetes.csv')

# Train model
model = train_svm_model(X_train, Y_train)

# Evaluate
metrics = evaluate_model(model, X_test, Y_test)
print(metrics)
```

## 🤖 Model Details

### Algorithm
**Support Vector Machine (SVM)** with linear kernel

### Data Preprocessing
- StandardScaler for feature normalization
- SMOTE for handling class imbalance
- Train-Test Split: 80-20

### Performance Metrics
- Accuracy
- Precision
- Recall (Sensitivity)
- F1-Score
- Specificity
- AUC-ROC

## 📊 Visualizations Included

- Class distribution (before and after SMOTE)
- Box plots for feature comparison
- Histograms for feature distributions
- Correlation heatmap
- Pairplot for feature relationships
- Violin plots for distribution analysis
- Feature importance bar chart

## ⚙️ Technologies Used

- **Python 3.8+**
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **matplotlib** - Data visualization
- **seaborn** - Statistical data visualization
- **scikit-learn** - Machine learning algorithms
- **imbalanced-learn (imblearn)** - SMOTE implementation

## 🔧 Configuration

No configuration files required. All parameters are set in the notebooks and Python modules with sensible defaults.

## 📈 Results & Reports

Comprehensive analysis and model evaluation are documented in the `results/` folder:

- **[Executive Report](results/REPORT.md)** - High-level findings, conclusions, and recommendations (start here!)
- **[Detailed Results](results/RESULTS.md)** - Technical metrics, confusion matrix, and performance breakdown

### Key Results Summary
- **Model Accuracy:** 77.92%
- **AUC-ROC:** 0.85
- **Recall (Diabetic Cases):** 79.73%
- **Precision:** 0.76
- **F1-Score:** 0.755
- **Status:** Suitable for screening, requires clinical validation for diagnosis

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 References

- [PIMA Indian Diabetes Dataset](https://www.kaggle.com/uciml/pima-indians-diabetes-database)
- [SMOTE: Synthetic Minority Over-sampling Technique](https://arxiv.org/abs/1106.1813)
- [scikit-learn Documentation](https://scikit-learn.org/)
- [imbalanced-learn Documentation](https://imbalanced-learn.org/)

## 💡 Future Improvements

- [ ] Try ensemble methods (Random Forest, Gradient Boosting)
- [ ] Implement deep learning models (Neural Networks)
- [ ] Cross-validation for robust evaluation
- [ ] Hyperparameter tuning with GridSearchCV
- [ ] Feature engineering (polynomial features, interactions)
- [ ] Deploy as a web application (Flask/Django)
- [ ] Add unit tests
- [ ] Create API endpoints

## 📞 Contact & Support

For questions or issues, please open an issue on GitHub or contact the project maintainer.

## 🙏 Acknowledgments

- Kaggle for providing the dataset
- scikit-learn and imbalanced-learn communities
- All contributors and users

---

**Last Updated:** November 20, 2025  
**Version:** 1.0.0  
**Status:** Active Development
