# Student Examination Readiness Prediction Using Machine Learning

## Project Overview
This project uses Machine Learning to predict students' readiness for their next examination based on their study habits and preparation activities.

## Dataset
- Total responses: 250 students
- Input features: 14
- Target: Readiness for next examination
- Classes: Not at all ready, Not ready, Partly ready, Ready, Very ready

## Machine Learning Models
Three classification algorithms were developed and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

## Best Model
Random Forest was selected based on its highest weighted F1-score.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

## Project Files
- `main.py` – Trains and evaluates the models.
- `predict.py` – Predicts examination readiness.
- `best_readiness_model.pkl` – Saved trained model.
- `exam_preparation_survey_250_respondents.xlsx` – Survey dataset.

## How to Run

Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn openpyxl joblib
```

Run the model training program:

```bash
python main.py
```

Run the prediction program:

```bash
python predict.py
```

## Project Purpose
This project demonstrates how supervised Machine Learning can be used to study student examination readiness using survey data.
