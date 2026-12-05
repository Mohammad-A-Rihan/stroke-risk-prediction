# AI-Based Stroke Risk Prediction System

Graduation project (Artificial Intelligence, Al-Zaytoonah University of Jordan, 2026).
A machine learning pipeline that predicts the risk of stroke from basic health and lifestyle data.

## Dataset
- 43,400 patient records, 12 original columns (`datasetStroke.csv`)
- Highly imbalanced: only 1.8% of records are stroke cases (783)
- Source: [Cerebral Stroke Dataset (Kaggle)](https://www.kaggle.com/datasets/viviansam/cerebral-stroke-dataset)

## Methodology
1. **Cleaning:** removed `id`, `Residence_type`, `ever_married`, `work_type` and 11 records with gender "Other"
2. **Missing values:** `bmi` filled with the median, `smoking_status` filled with "Unknown"
3. **Outliers:** IQR clipping on `avg_glucose_level` and `bmi`
4. **Encoding:** Label Encoding (gender), One-Hot Encoding (smoking status)
5. **Split & scaling:** 80/20 stratified split, StandardScaler
6. **Imbalance handling:** SMOTE applied on the training set only
7. **Models:** Logistic Regression, Random Forest, SVM, XGBoost
8. **Tuning:** classification threshold analysis (0.4 - 0.7)

## Results (test set: 8,678 records, 157 stroke cases)

| Model | Recall (stroke) | Precision (stroke) | Accuracy |
|---|---|---|---|
| **Logistic Regression** | **0.76** | 0.05 | 0.76 |
| SVM | 0.73 | 0.05 | 0.76 |
| XGBoost | 0.34 | 0.05 | 0.87 |
| Random Forest | 0.16 | 0.05 | 0.93 |

**Final model: Logistic Regression** (AUC-ROC = 0.834), chosen for its highest recall,
since missing a real stroke case is more costly than a false alarm in a screening setting.

## Limitations
- Low precision (~5%): most positive predictions are false alarms
- SMOTE generates synthetic training data; results should be validated on real clinical data
- This is an educational project, not a medical diagnostic tool

## How to run
1. Install the libraries:
   `pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost joblib`
2. Put `datasetStroke.csv` in the same folder as the notebook
3. Open `GraduationPro.ipynb` in Jupyter and run all cells

## Author
Mohammad Rihan
