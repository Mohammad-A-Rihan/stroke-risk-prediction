# StrokeSense AI - AI-Based Stroke Risk Prediction System

Graduation project (Artificial Intelligence, Al-Zaytoonah University of Jordan, 2026, team of 3).
A complete system: a machine learning model trained on 43,400 patient records, served through a
Flask web application with an interactive interface.

> Educational project. It is not a medical diagnostic tool.

## Features
- **Risk prediction:** enter age, gender, BMI, glucose level, hypertension, heart disease and smoking status to get a stroke risk probability (Low / Medium / High)
- **Lab report extraction:** upload a medical report (image or PDF) and the fields are extracted automatically using an LLM (Groq API)
- **Medical chatbot:** an assistant for general questions about stroke and cardiovascular health (Arabic and English)

## Project structure
```
.
├── app.py                  # Flask server (prediction, chat, report extraction)
├── templates/index.html    # Web interface
├── stroke_model.pkl        # Trained Logistic Regression model
├── scaler.pkl              # Fitted StandardScaler
├── GraduationPro.ipynb     # Data analysis, preprocessing and model training
├── datasetStroke.csv       # Dataset
└── requirements.txt
```

## Machine learning pipeline
Full details are in `GraduationPro.ipynb`.

- **Dataset:** [Cerebral Stroke Dataset (Kaggle)](https://www.kaggle.com/datasets/viviansam/cerebral-stroke-dataset), 43,400 records, only 1.8% stroke cases
- **Preprocessing:** missing values (median for BMI), IQR outlier clipping, encoding, StandardScaler
- **Imbalance handling:** SMOTE on the training set only
- **Models compared:** Logistic Regression, Random Forest, SVM, XGBoost
- **Final model:** Logistic Regression, chosen for the highest recall

| Model | Recall (stroke) | Precision (stroke) | Accuracy |
|---|---|---|---|
| **Logistic Regression** | **0.76** | 0.05 | 0.76 |
| SVM | 0.73 | 0.05 | 0.76 |
| XGBoost | 0.34 | 0.05 | 0.87 |
| Random Forest | 0.16 | 0.05 | 0.93 |

Test set: 8,678 records (157 stroke cases). AUC-ROC of the final model: 0.834.

**Limitations:** precision is low (~5%), so most positive predictions are false alarms. SMOTE generates synthetic training data, so results should be validated on real clinical data.

## How to run locally
1. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional, for the chatbot and report extraction) get a free API key from [Groq](https://console.groq.com) and set it as an environment variable:
   - Windows (PowerShell): `$env:GROQ_API_KEY="your_key_here"`
   - Linux / macOS: `export GROQ_API_KEY="your_key_here"`
3. Start the server:
   ```bash
   python app.py
   ```
4. Open http://localhost:5000 in your browser

The risk prediction works without an API key. Only the chatbot and the report extraction need it.

## Technologies
Python, Flask, scikit-learn, XGBoost, imbalanced-learn, pandas, NumPy, HTML/CSS/JavaScript, Groq API (LLM)

## Team
Mohammad Rihan and teammates
