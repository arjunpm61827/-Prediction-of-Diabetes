# Data Folder

This folder contains datasets used in the Diabetes Prediction project.

## Dataset Details

### diabetes.csv
- **Source:** PIMA Indian Diabetes Database (UCI Machine Learning Repository)
- **Samples:** 768 patient records
- **Features:** 8 medical measurements + 1 target variable
- **Size:** ~30 KB
- **Format:** CSV

**Included in repository:** Yes — a copy of `diabetes.csv` has been added to this folder.
- **Provided by:** User (downloaded from Kaggle: https://www.kaggle.com/uciml/pima-indians-diabetes-database)
### File Structure
```
diabetes.csv
├── Pregnancies: Number of times pregnant (numeric)
├── Glucose: Plasma glucose concentration (numeric)
├── BloodPressure: Diastolic blood pressure in mm Hg (numeric)
├── SkinThickness: Triceps skin fold thickness in mm (numeric)
├── Insulin: 2-Hour serum insulin in mu U/ml (numeric)
├── BMI: Body Mass Index (numeric)
├── DiabetesPedigreeFunction: A function that represents family history (numeric)
├── Age: Age in years (numeric)
└── Outcome: Target variable (0 = Non-diabetic, 1 = Diabetic)
```

## How to Use

1. Download the dataset from [Kaggle](https://www.kaggle.com/uciml/pima-indians-diabetes-database)
2. Place `diabetes.csv` in this folder
3. The notebooks will automatically load it

```python
import pandas as pd
df = pd.read_csv('data/diabetes.csv')
```

## Data Statistics

| Statistic | Value |
|-----------|-------|
| Total Records | 768 |
| Non-Diabetic (0) | 500 (65%) |
| Diabetic (1) | 268 (35%) |
| Missing Values | 0 |
| Duplicates | 0 |
| Features | 8 |

## Important Notes

⚠️ **Disclaimer:** This dataset is for educational and research purposes only. It should not be used for real clinical diagnosis without professional medical review.

## License

The PIMA Indian Diabetes Dataset is publicly available and used for research purposes. Please cite the original source when using this data.

### Original Citation:
> Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., & Johannes, R.S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. In Proceedings of the Symposium on Computer Applications and Medical Care (pp. 261-265). IEEE Computer Society Press.

## Additional Resources

- [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Pima+Indians+Diabetes)
- [Kaggle Dataset](https://www.kaggle.com/uciml/pima-indians-diabetes-database)
- [Google Scholar - PIMA Dataset](https://scholar.google.com/scholar?q=PIMA+Indian+Diabetes)

---

Last Updated: November 20, 2025
