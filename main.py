
# ============================================================
# STUDENT EXAMINATION READINESS PREDICTION USING MACHINE LEARNING
# ============================================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score
)

# -------------------- STEP 1: FILE SETTINGS --------------------

DATA_FILE = "exam_preparation_survey_250_respondents.xlsx"
TARGET = "Readiness for next examination"
ID_COLUMN = "Respondent ID"

OUTPUT_FOLDER = "project_outputs"
MODEL_FILE = "best_readiness_model.pkl"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("\n========== STUDENT EXAMINATION READINESS PROJECT ==========")

# -------------------- STEP 2: LOAD DATASET --------------------

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}"
    )

df = pd.read_excel(DATA_FILE)

print("\nDATASET LOADED SUCCESSFULLY")
print("Dataset shape:", df.shape)

print("\nFIRST FIVE RECORDS")
print(df.head())

print("\nCOLUMN NAMES")
print(df.columns.tolist())

# -------------------- STEP 3: DATASET CHECKING --------------------

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

if TARGET not in df.columns:
    raise ValueError(f"Target column not found: {TARGET}")

if ID_COLUMN not in df.columns:
    raise ValueError(f"ID column not found: {ID_COLUMN}")

# Remove rows with missing target values
df = df.dropna(subset=[TARGET]).copy()

# Remove extra spaces from text values
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip()

# Check that enough records remain
if len(df) == 0:
    raise ValueError("No records available after data cleaning.")

if df[TARGET].nunique() < 2:
    raise ValueError("At least two target classes are required.")

# -------------------- STEP 4: TARGET DISTRIBUTION --------------------

print("\nREADINESS DISTRIBUTION")
print(df[TARGET].value_counts())

plt.figure(figsize=(9, 5))

df[TARGET].value_counts().plot(kind="bar")

plt.title("Student Examination Readiness Distribution")
plt.xlabel("Readiness Category")
plt.ylabel("Number of Students")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_FOLDER, "readiness_distribution.png"),
    dpi=300
)

plt.close()

# -------------------- STEP 5: PREPARE FEATURES AND TARGET --------------------

X = df.drop(columns=[ID_COLUMN, TARGET])
y = df[TARGET].astype(str)

feature_columns = X.columns.tolist()
class_names = sorted(y.unique())

print("\nINPUT FEATURES:", len(feature_columns))
print("READINESS CATEGORIES:", class_names)

# -------------------- STEP 6: SPLIT DATASET --------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING RECORDS:", len(X_train))
print("TESTING RECORDS:", len(X_test))

# -------------------- STEP 7: PREPROCESSING --------------------

numeric_preprocessor = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_preprocessor = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_preprocessor,
            make_column_selector(dtype_include=np.number)
        ),
        (
            "categorical",
            categorical_preprocessor,
            make_column_selector(dtype_exclude=np.number)
        )
    ]
)

# -------------------- STEP 8: SELECT MODELS --------------------

models = {

    "Logistic Regression": {
        "model": LogisticRegression(
            max_iter=3000,
            random_state=42
        ),
        "params": {
            "classifier__C": [0.1, 1, 10],
            "classifier__class_weight": [None, "balanced"]
        }
    },

    "Decision Tree": {
        "model": DecisionTreeClassifier(
            random_state=42
        ),
        "params": {
            "classifier__max_depth": [3, 5, 10, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__class_weight": [None, "balanced"]
        }
    },

    "Random Forest": {
        "model": RandomForestClassifier(
            random_state=42
        ),
        "params": {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [None, 5, 10],
            "classifier__class_weight": [None, "balanced"]
        }
    }
}

trained_models = {}
results = []
predictions = {}

# -------------------- STEP 9: TUNE, TRAIN AND EVALUATE MODELS --------------------

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

for model_name, model_info in models.items():

    print(f"\n========== {model_name} ==========")

    model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model_info["model"])
    ])

    # Hyperparameter tuning
    grid_search = GridSearchCV(
        estimator=model_pipeline,
        param_grid=model_info["params"],
        scoring="f1_weighted",
        cv=cv,
        n_jobs=-1,
        refit=True
    )

    print("\nTuning model. Please wait...")

    grid_search.fit(X_train, y_train)

    # Get the best tuned model
    best_pipeline = grid_search.best_estimator_

    # Make predictions
    y_pred = best_pipeline.predict(X_test)

    predictions[model_name] = y_pred
    trained_models[model_name] = best_pipeline

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # Calculate multiclass ROC-AUC
    roc_auc = np.nan

    try:
        probabilities = best_pipeline.predict_proba(X_test)

        roc_auc = roc_auc_score(
            y_test,
            probabilities,
            labels=best_pipeline.classes_,
            multi_class="ovr",
            average="weighted"
        )

    except (ValueError, AttributeError) as error:
        print("ROC-AUC could not be calculated:", error)

    # Store model results
    results.append({
        "Model": model_name,
        "CV F1-Score": grid_search.best_score_,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc
    })

    # Display best settings
    print("\nBEST PARAMETERS")
    print(grid_search.best_params_)

    print("\nBEST CROSS-VALIDATION F1-SCORE")
    print(round(grid_search.best_score_, 4))

    print("\nTEST RESULTS")
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1-Score :", round(f1, 4))

    print(
        "ROC-AUC  :",
        round(roc_auc, 4) if not np.isnan(roc_auc) else "N/A"
    )

    print("\nCLASSIFICATION REPORT")

    print(classification_report(
        y_test,
        y_pred,
        labels=class_names,
        zero_division=0
    ))

# -------------------- STEP 10: MODEL COMPARISON --------------------

results_df = pd.DataFrame(results)

print("\n========== MODEL PERFORMANCE COMPARISON ==========")

print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    os.path.join(OUTPUT_FOLDER, "model_comparison.csv"),
    index=False
)

# -------------------- STEP 11: ACCURACY COMPARISON GRAPH --------------------

plt.figure(figsize=(8, 5))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"]
)

plt.title("Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_FOLDER, "accuracy_comparison.png"),
    dpi=300
)

plt.close()

# -------------------- STEP 12: CONFUSION MATRICES --------------------

fig, axes = plt.subplots(1, 3, figsize=(19, 6))

for ax, model_name in zip(axes, models.keys()):

    cm = confusion_matrix(
        y_test,
        predictions[model_name],
        labels=class_names
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        xticks_rotation=45,
        colorbar=False
    )

    ax.set_title(model_name)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_FOLDER, "confusion_matrices.png"),
    dpi=300
)

plt.close()

# -------------------- STEP 13: PRECISION, RECALL AND F1 GRAPH --------------------

metrics_plot = results_df.set_index("Model")[
    ["Precision", "Recall", "F1-Score"]
]

metrics_plot.plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Precision, Recall and F1-Score Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_FOLDER, "performance_comparison.png"),
    dpi=300
)

plt.close()

# -------------------- STEP 14: RANDOM FOREST FEATURE IMPORTANCE --------------------

random_forest_pipeline = trained_models["Random Forest"]

rf_classifier = random_forest_pipeline.named_steps["classifier"]

rf_preprocessor = random_forest_pipeline.named_steps["preprocessor"]

feature_names = rf_preprocessor.get_feature_names_out()

importance_values = rf_classifier.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 IMPORTANT FEATURES")

print(
    importance_df.head(15).to_string(index=False)
)

importance_df.to_csv(
    os.path.join(OUTPUT_FOLDER, "feature_importance.csv"),
    index=False
)

top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 15 Important Features - Random Forest")
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_FOLDER, "feature_importance.png"),
    dpi=300
)

plt.close()

# -------------------- STEP 15: SELECT BEST MODEL --------------------

best_row = results_df.sort_values(
    by="F1-Score",
    ascending=False
).iloc[0]

best_model_name = best_row["Model"]

best_model = trained_models[best_model_name]

print("\n========== BEST MODEL ==========")

print("Best Model:", best_model_name)

print(
    "Best Test F1-Score:",
    round(best_row["F1-Score"], 4)
)

# -------------------- STEP 16: SAVE BEST MODEL --------------------

saved_data = {
    "model": best_model,
    "model_name": best_model_name,
    "feature_columns": feature_columns,
    "target_column": TARGET,
    "class_names": class_names
}

joblib.dump(
    saved_data,
    MODEL_FILE
)

print("\nBEST MODEL SAVED SUCCESSFULLY")
print("Saved file:", MODEL_FILE)

# -------------------- STEP 17: PROJECT COMPLETION --------------------

print("\n========== PROJECT COMPLETED ==========")

print("All three models trained and evaluated.")
print("Hyperparameter tuning completed.")
print("Model comparison completed.")
print("Feature importance analysis completed.")
print("Best model saved successfully.")

print("\nOUTPUT FILES")
print("Model:", MODEL_FILE)
print("Graphs and CSV files:", OUTPUT_FOLDER)

print("\nGenerated graph files:")
print("1. readiness_distribution.png")
print("2. accuracy_comparison.png")
print("3. confusion_matrices.png")
print("4. performance_comparison.png")
print("5. feature_importance.png")

print("\nPROJECT EXECUTION FINISHED SUCCESSFULLY!")
