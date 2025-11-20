# Quick Start Guide

Get started with the Diabetes Prediction project in 5 minutes!

## Prerequisites

- Python 3.7+
- pip or conda
- Git (optional)

## Installation

### 1️⃣ Clone or Download the Repository

```bash
# Clone from GitHub
git clone https://github.com/yourusername/Diabetes-Prediction.git
cd Diabetes-Prediction

# Or download as ZIP and extract
```

### 2️⃣ Create Virtual Environment (Recommended)

```bash
# Create
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate

# Linux/Mac:
source venv/bin/activate
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Add Dataset

1. Download `diabetes.csv` from [Kaggle](https://www.kaggle.com/uciml/pima-indians-diabetes-database)
2. Place it in the `data/` folder

### 5️⃣ Run Notebooks

```bash
jupyter notebook
```

Then open and run:
1. `notebooks/01_Diabetes_Prediction.ipynb`
2. `notebooks/02_Diabetes_Visualization.ipynb`
3. `notebooks/03_SMOTE_Diabetes_Analysis_with_SMOTE.ipynb`

---

## Basic Usage

### In Jupyter Notebook

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE

# Load data
df = pd.read_csv('data/diabetes.csv')

# Prepare features and target
X = df.drop('Outcome', axis=1)
Y = df['Outcome']

# Apply SMOTE
smote = SMOTE(random_state=42)
X_balanced, Y_balanced = smote.fit_resample(X, Y)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_balanced)

# Split data
X_train, X_test, Y_train, Y_test = train_test_split(
    X_scaled, Y_balanced, test_size=0.2, random_state=42
)

# Train model
model = svm.SVC(kernel='linear')
model.fit(X_train, Y_train)

# Evaluate
accuracy = accuracy_score(Y_test, model.predict(X_test))
print(f"Accuracy: {accuracy:.2%}")
```

### Command Line Usage

```bash
# Test installation
python -c "import pandas; import sklearn; print('All dependencies installed!')"

# Run a quick test
python -c "
import pandas as pd
df = pd.read_csv('data/diabetes.csv')
print(f'Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features')
"
```

---

## Project Structure

```
Diabetes-Prediction/
├── README.md                          # Main documentation
├── LICENSE                            # MIT License
├── requirements.txt                   # Dependencies
├── CONTRIBUTING.md                    # Contribution guide
│
├── data/
│   ├── README.md                      # Data documentation
│   └── diabetes.csv                   # Dataset
│
├── notebooks/
│   ├── 01_Diabetes_Prediction.ipynb   # Model training
│   ├── 02_Diabetes_Visualization.ipynb # EDA & visualization
│   └── 03_SMOTE_Diabetes_Analysis_with_SMOTE.ipynb # SMOTE analysis
│
├── src/
│   ├── __init__.py
│   ├── data_processing.py             # Data pipeline
│   ├── model.py                       # Model training
│   └── utils.py                       # Utility functions
│
├── docs/
│   ├── METHODOLOGY.md                 # How it works
│   ├── RESULTS.md                     # Model performance
│   └── TROUBLESHOOTING.md             # Help & solutions
│
└── results/
    └── model_performance.txt          # Outputs
```

---

## Common Tasks

### Run Model Training
```bash
# Open Jupyter
jupyter notebook

# Run 01_Diabetes_Prediction.ipynb
```

### View Visualizations
```bash
# Run 02_Diabetes_Visualization.ipynb in Jupyter
```

### Explore SMOTE Impact
```bash
# Run 03_SMOTE_Diabetes_Analysis_with_SMOTE.ipynb
```

### Use as Python Module

```python
from src.data_processing import load_and_preprocess_data
from src.model import train_model, evaluate_model

# Load data
X_train, X_test, Y_train, Y_test = load_and_preprocess_data('data/diabetes.csv')

# Train
model = train_model(X_train, Y_train)

# Evaluate
metrics = evaluate_model(model, X_test, Y_test)
```

---

## Key Results

- **Model Accuracy:** ~78%
- **Precision:** 0.76
- **Recall:** 0.75
- **F1-Score:** 0.755
- **AUC-ROC:** 0.85

---

## Troubleshooting

### Issue: "ModuleNotFoundError"
```bash
pip install -r requirements.txt
```

### Issue: "FileNotFoundError: diabetes.csv"
```bash
# Place diabetes.csv in data/ folder
ls data/  # Verify file exists
```

### Issue: "Kernel dies in Jupyter"
```bash
# Restart kernel
# Kernel > Restart (in Jupyter menu)
```

For more help, see [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)

---

## Next Steps

1. ✅ Read [README.md](README.md) for full project details
2. ✅ Run the notebooks in order
3. ✅ Check [METHODOLOGY.md](docs/METHODOLOGY.md) to understand the approach
4. ✅ Review [RESULTS.md](docs/RESULTS.md) for model performance
5. ✅ Consider [improvements and future work](README.md#-future-improvements)

---

## Get Help

- 📖 Check the [main README](README.md)
- 🔧 Visit [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)
- 📚 Read [METHODOLOGY.md](docs/METHODOLOGY.md)
- 🐛 Open an issue on GitHub

---

**Happy learning! 🎉**

For questions or suggestions, feel free to contribute or open an issue.

---

Version: 1.0  
Last Updated: November 2024
