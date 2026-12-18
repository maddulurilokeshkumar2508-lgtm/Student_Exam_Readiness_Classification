
# ============================================================
# STUDENT EXAMINATION READINESS PREDICTION
# ============================================================

import joblib
import pandas as pd

DATA_FILE = "exam_preparation_survey_250_respondents.xlsx"
MODEL_FILE = "best_readiness_model.pkl"

# -------------------- STEP 1: LOAD DATA AND MODEL --------------------

print("\n========== STUDENT READINESS PREDICTION ==========")

try:
    df = pd.read_excel(DATA_FILE)
    saved_data = joblib.load(MODEL_FILE)

except FileNotFoundError as error:
    print("\nRequired file not found:", error)
    print("Please run main.py first to train and save the model.")
    raise SystemExit

model = saved_data["model"]
feature_columns = saved_data["feature_columns"]

print("Model loaded:", saved_data["model_name"])

# -------------------- STEP 2: GET STUDENT ANSWERS --------------------

student_answers = {}

print("\nAnswer the following questions.")
print("Enter the number shown beside your answer.\n")

for column in feature_columns:

    options = sorted(
        df[column].dropna().unique().tolist(),
        key=lambda value: str(value).lower()
    )

    print("\n" + column)

    for number, option in enumerate(options, start=1):
        print(f"{number}. {option}")

    while True:
        try:
            choice = int(input("Enter your choice number: "))

            if 1 <= choice <= len(options):
                student_answers[column] = options[choice - 1]
                break

            print("Invalid choice. Please select a number from the list.")

        except ValueError:
            print("Please enter a number.")

# -------------------- STEP 3: PREPARE INPUT DATA --------------------

student_df = pd.DataFrame(
    [student_answers],
    columns=feature_columns
)

# -------------------- STEP 4: PREDICT READINESS --------------------

prediction = model.predict(student_df)[0]

print("\n========== PREDICTION RESULT ==========")
print("Predicted Examination Readiness:", prediction)

# -------------------- STEP 5: SHOW PREDICTION PROBABILITIES --------------------

if hasattr(model, "predict_proba"):

    probabilities = model.predict_proba(student_df)[0]

    probability_df = pd.DataFrame({
        "Readiness Category": model.classes_,
        "Prediction Probability": probabilities
    })

    probability_df = probability_df.sort_values(
        by="Prediction Probability",
        ascending=False
    )

    print("\nPREDICTION PROBABILITIES")

    for _, row in probability_df.iterrows():
        print(
            f"{row['Readiness Category']}: "
            f"{row['Prediction Probability'] * 100:.2f}%"
        )

print("\nPrediction completed successfully!")
