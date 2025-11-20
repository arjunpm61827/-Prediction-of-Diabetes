# Troubleshooting Guide

## Common Issues & Solutions

### 1. Dataset Loading Issues

#### Issue: "FileNotFoundError: diabetes.csv not found"

**Causes:**
- File path is incorrect
- File is in wrong location
- Typo in filename

**Solutions:**
```bash
# Check file location
ls data/  # or: dir data/ (Windows)

# Make sure file is named exactly: diabetes.csv
# Place it in the data/ folder
```

**Code Fix:**
```python
import os
# Verify path exists
assert os.path.exists('data/diabetes.csv'), "Dataset file not found!"

# Use absolute path if needed
import pandas as pd
df = pd.read_csv('data/diabetes.csv')
```

---

### 2. Missing Dependencies

#### Issue: "ModuleNotFoundError: No module named 'sklearn'" or similar

**Cause:** Required packages not installed

**Solution:**
```bash
# Install all dependencies
pip install -r requirements.txt

# Or install individual package
pip install scikit-learn
pip install imbalanced-learn
```

**Verify Installation:**
```python
import sklearn
import imblearn
print(f"scikit-learn version: {sklearn.__version__}")
print(f"imbalanced-learn version: {imblearn.__version__}")
```

---

### 3. Memory Issues

#### Issue: "MemoryError" when running SMOTE or large operations

**Causes:**
- Dataset too large
- Too many synthetic samples
- Running other memory-intensive programs

**Solutions:**

**Option 1: Reduce SMOTE samples**
```python
from imblearn.over_sampling import SMOTE

# Generate fewer synthetic samples
smote = SMOTE(k_neighbors=3, random_state=42)
X_balanced, Y_balanced = smote.fit_resample(X, Y)
```

**Option 2: Process in batches**
```python
# Process smaller subsets
batch_size = 100
for i in range(0, len(data), batch_size):
    batch = data[i:i+batch_size]
    # Process batch
```

**Option 3: Free up memory**
```bash
# Close other applications
# Clear Python variables
import gc
gc.collect()
```

---

### 4. SMOTE Issues

#### Issue: "ValueError: The number of classes is not equal to 2"

**Cause:** Target variable has more than 2 classes or unexpected values

**Solution:**
```python
# Check unique values in target
print(Y.unique())
print(Y.value_counts())

# Ensure only 0 and 1
assert Y.isin([0, 1]).all(), "Target variable must be 0 or 1"
```

#### Issue: "RuntimeError: The number of samples is less than the kernel size"

**Cause:** SMOTE k_neighbors > number of samples

**Solution:**
```python
from imblearn.over_sampling import SMOTE

# Reduce k_neighbors
smote = SMOTE(k_neighbors=2)  # Default is 5
X_balanced, Y_balanced = smote.fit_resample(X, Y)
```

---

### 5. Data Preprocessing Issues

#### Issue: "ValueError: could not convert string to float"

**Cause:** Data contains non-numeric values

**Solution:**
```python
import pandas as pd

# Check for non-numeric values
print(df.dtypes)
print(df.isnull().sum())

# Remove non-numeric columns
df = df.select_dtypes(include=['number'])

# Or convert specific columns
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
```

#### Issue: "StandardScaler not working correctly"

**Cause:** Fitting and transforming on wrong data

**Solution:**
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

# FIT on training data ONLY
scaler.fit(X_train)

# Transform both train and test
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# DON'T do this:
# scaler.fit(X_train)
# scaler.fit(X_test)  # Wrong! Will leak test data info
```

---

### 6. Model Training Issues

#### Issue: "SVM training is very slow"

**Causes:**
- Dataset is too large
- Features not normalized
- Wrong kernel selection

**Solutions:**

**Option 1: Use faster kernel**
```python
from sklearn import svm
# Linear kernel is faster than RBF
classifier = svm.SVC(kernel='linear')
```

**Option 2: Reduce training set**
```python
# Sample training data
from sklearn.utils import shuffle
X_train_sample, Y_train_sample = shuffle(X_train, Y_train)
X_train_sample = X_train_sample[:500]  # Use 500 samples
Y_train_sample = Y_train_sample[:500]

classifier.fit(X_train_sample, Y_train_sample)
```

**Option 3: Feature scaling**
```python
# Always scale before SVM
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
```

#### Issue: "Model accuracy is too low"

**Causes:**
- Features not properly scaled
- Class imbalance affecting training
- Model not converged
- Hyperparameters not tuned

**Solutions:**

**1. Verify data preprocessing**
```python
# Check feature scaling
print(X_train.mean())  # Should be ~0
print(X_train.std())   # Should be ~1

# Check class distribution
print(Y_train.value_counts())
```

**2. Use better hyperparameters**
```python
from sklearn.model_selection import GridSearchCV
from sklearn import svm

param_grid = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf']
}

grid = GridSearchCV(svm.SVC(), param_grid, cv=5)
grid.fit(X_train, Y_train)
print(grid.best_params_)
```

**3. Verify SMOTE application**
```python
# Make sure you're using balanced data
print(f"Class distribution: {Y_train_balanced.value_counts()}")
```

---

### 7. Jupyter Notebook Issues

#### Issue: "Kernel keeps dying" or "Kernel timeout"

**Causes:**
- Out of memory
- Infinite loops in code
- Too many large visualizations

**Solutions:**
```bash
# Restart kernel
# Method 1: Kernel > Restart in menu
# Method 2: Ctrl+. shortcut

# Close and reopen notebook
# Clear output: Cell > All Output > Clear
```

#### Issue: "Visualizations not showing"

**Cause:** Missing matplotlib configuration

**Solution:**
```python
import matplotlib.pyplot as plt

# Add at beginning of notebook
%matplotlib inline

# Then create plots
plt.figure(figsize=(10, 6))
plt.plot([1, 2, 3])
plt.show()
```

---

### 8. Environment Issues

#### Issue: "Virtual environment not activating"

**Solution:**
```bash
# Create fresh virtual environment
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate

# Linux/Mac:
source venv/bin/activate

# Verify activation (should see (venv) in prompt)

# Install dependencies
pip install -r requirements.txt
```

#### Issue: "Python version incompatibility"

**Check Python version:**
```bash
python --version

# Should be 3.7 or higher
# If not, update Python
```

---

### 9. File Path Issues

#### Issue: "Cannot find file" on Windows vs Linux

**Solution: Use pathlib**
```python
from pathlib import Path

# Works on all platforms
data_path = Path('data') / 'diabetes.csv'
df = pd.read_csv(data_path)

# Or use raw strings on Windows
df = pd.read_csv(r'data\diabetes.csv')
```

---

### 10. Version Conflicts

#### Issue: "ImportError" or unexpected behavior with libraries

**Check installed versions:**
```bash
pip list
pip show scikit-learn
```

**Update packages:**
```bash
pip install --upgrade -r requirements.txt
```

**Create reproducible environment:**
```bash
# Save current environment
pip freeze > requirements-freeze.txt

# Use in future installations
pip install -r requirements-freeze.txt
```

---

## Debugging Tips

### 1. Enable Verbose Output
```python
import warnings
warnings.filterwarnings('ignore')  # Or 'default' to show all

import logging
logging.basicConfig(level=logging.DEBUG)
```

### 2. Print Debug Info
```python
# Check data shapes
print(f"Shape: {X_train.shape}")
print(f"Classes: {Y_train.unique()}")
print(f"Mean: {X_train.mean()}, Std: {X_train.std()}")
```

### 3. Use Assertions
```python
assert X_train.shape[0] > 0, "Training data is empty"
assert not X_train.isnull().any().any(), "Data contains NaN"
assert Y_train.isin([0, 1]).all(), "Invalid target values"
```

### 4. Test in Smaller Batches
```python
# Test with small data first
X_test = X_train[:10]
y_test = Y_train[:10]
model.fit(X_test, y_test)
```

---

## Getting Help

If you can't find a solution here:

1. **Check GitHub Issues** - Search similar problems
2. **Stack Overflow** - Ask with specific error message
3. **Official Documentation:**
   - [scikit-learn](https://scikit-learn.org/)
   - [imbalanced-learn](https://imbalanced-learn.org/)
   - [pandas](https://pandas.pydata.org/)
4. **Open an Issue** - Describe your problem clearly

---

**Last Updated:** November 2024
