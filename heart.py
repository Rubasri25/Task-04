
# ============================================================
# HEALTHCARE DATA ANALYSIS AND HEART DISEASE PREDICTION
# Real-World Data Project
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# ============================================================
# 1. PROJECT SETUP
# ============================================================

DATA_FILE = "heart.csv"
GRAPH_FOLDER = "graphs"

os.makedirs(GRAPH_FOLDER, exist_ok=True)

sns.set_theme(style="whitegrid")

print("\n" + "=" * 65)
print(" HEALTHCARE DATA ANALYSIS AND HEART DISEASE PREDICTION")
print("=" * 65)

# ============================================================
# 2. LOAD DATASET
# ============================================================

if not os.path.exists(r"C:\Users\acer\Downloads\archive (4)\HeartDiseaseTrain-Test.csv"):
    raise FileNotFoundError(
        f"{r"C:\Users\acer\Downloads\archive (4)\HeartDiseaseTrain-Test.csv"} not found! Check your dataset path."
    )
    

df = pd.read_csv(r"C:\Users\acer\Downloads\archive (4)\HeartDiseaseTrain-Test.csv")

print("\n========== ORIGINAL DATASET ==========")
print("Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe(include="all"))

# Remove unnecessary index columns
df = df.loc[:, ~df.columns.astype(str).str.contains("^Unnamed")]

# ============================================================
# 3. DATA CLEANING
# ============================================================

print("\n========== DATA CLEANING ==========")

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

df = df.drop_duplicates().copy()

# Normalize column names for easier identification
df.columns = [str(c).strip() for c in df.columns]

# Find target column
target_candidates = [
    "target", "num", "output", "heartdisease",
    "heart_disease", "heart disease", "condition", "class"
]

target_col = next(
    (
        c for c in df.columns
        if c.lower().replace(" ", "").replace("-", "_")
        in target_candidates
    ),
    None
)

if target_col is None:
    raise ValueError(
        "Target column not found. Check your CSV columns. "
        "Expected target, num, output or HeartDisease."
    )

# Remove records without a target
df = df.dropna(subset=[target_col]).copy()

# Convert common UCI target values: 0 = no disease, 1-4 = disease
if target_col.lower() == "num":
    df[target_col] = (pd.to_numeric(df[target_col], errors="coerce") > 0).astype(float)
    df = df.dropna(subset=[target_col])

# Encode target values into numeric classes
target_encoder = LabelEncoder()
df[target_col] = target_encoder.fit_transform(df[target_col].astype(str))

if df[target_col].nunique() < 2:
    raise ValueError("The target must contain at least two classes.")

print("\nDataset after cleaning:")
print("Shape:", df.shape)
print("Target column:", target_col)
print("Target classes:", list(target_encoder.classes_))

print("\nMissing Values:")
print(df.isnull().sum())

# ============================================================
# 4. EXPLORATORY DATA ANALYSIS
# ============================================================

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

print("\nTarget Distribution:")
print(df[target_col].value_counts())

numeric_df = df.select_dtypes(include=np.number)

print("\nNumerical Column Summary:")
print(numeric_df.describe())

# Save target distribution graph
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x=target_col)
plt.title("Heart Disease Class Distribution")
plt.xlabel("Encoded Disease Class")
plt.ylabel("Number of Patients")
plt.tight_layout()
plt.savefig(f"{GRAPH_FOLDER}/01_target_distribution.png", dpi=300)
plt.close()

# ============================================================
# 5. AGE DISTRIBUTION
# ============================================================

age_col = next(
    (c for c in df.columns if c.lower() == "age"), None
)

if age_col:
    plt.figure(figsize=(8, 5))
    sns.histplot(df[age_col].dropna(), bins=20, kde=True)
    plt.title("Patient Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Number of Patients")
    plt.tight_layout()
    plt.savefig(f"{GRAPH_FOLDER}/02_age_distribution.png", dpi=300)
    plt.close()

    print("\nAverage Patient Age:", round(df[age_col].mean(), 2))

# ============================================================
# 6. GENDER DISTRIBUTION
# ============================================================

gender_col = next(
    (c for c in df.columns if c.lower() in ["sex", "gender"]), None
)

if gender_col:
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x=gender_col, hue=gender_col, legend=False)
    plt.title("Patient Gender Distribution")
    plt.xlabel("Gender")
    plt.ylabel("Number of Patients")
    plt.tight_layout()
    plt.savefig(f"{GRAPH_FOLDER}/03_gender_distribution.png", dpi=300)
    plt.close()

# ============================================================
# 7. CHOLESTEROL ANALYSIS
# ============================================================

chol_col = next(
    (c for c in df.columns if c.lower() in ["chol", "cholesterol"]), None
)

if chol_col:
    plt.figure(figsize=(8, 5))
    sns.histplot(df[chol_col].dropna(), bins=20, kde=True)
    plt.title("Cholesterol Level Distribution")
    plt.xlabel("Cholesterol")
    plt.ylabel("Number of Patients")
    plt.tight_layout()
    plt.savefig(f"{GRAPH_FOLDER}/04_cholesterol_analysis.png", dpi=300)
    plt.close()

    print("Average Cholesterol:", round(df[chol_col].mean(), 2))

# ============================================================
# 8. BLOOD PRESSURE ANALYSIS
# ============================================================

bp_col = next(
    (c for c in df.columns
     if c.lower() in ["trestbps", "restingbp", "resting blood pressure"]),
    None
)

if bp_col:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x=target_col, y=bp_col)
    plt.title("Blood Pressure vs Heart Disease Class")
    plt.xlabel("Encoded Disease Class")
    plt.ylabel("Resting Blood Pressure")
    plt.tight_layout()
    plt.savefig(f"{GRAPH_FOLDER}/05_blood_pressure_analysis.png", dpi=300)
    plt.close()

# ============================================================
# 9. CORRELATION HEATMAP
# ============================================================

corr = numeric_df.corr()

plt.figure(figsize=(12, 9))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Healthcare Dataset Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{GRAPH_FOLDER}/06_correlation_heatmap.png", dpi=300)
plt.close()

# ============================================================
# 10. PREPARE DATA FOR MACHINE LEARNING
# ============================================================

print("\n========== MACHINE LEARNING ==========")

X = df.drop(columns=[target_col])
y = df[target_col]

# Remove columns with only one unique value
X = X.loc[:, X.nunique(dropna=False) > 1]

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()

# Preprocessing for numerical data
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Preprocessing for categorical data
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Random Forest classification model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# Split dataset
stratify_value = y if y.value_counts().min() >= 2 else None

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=stratify_value
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# Train model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# ============================================================
# 11. MODEL PERFORMANCE
# ============================================================

print("\n========== MODEL EVALUATION ==========")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Save model metrics
metrics = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Score": [accuracy, precision, recall, f1]
})

metrics.to_csv("model_metrics.csv", index=False)

# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=target_encoder.classes_,
    yticklabels=target_encoder.classes_
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig(f"{GRAPH_FOLDER}/07_confusion_matrix.png", dpi=300)
plt.close()

# ============================================================
# 13. ROC CURVE AND AUC
# ============================================================

if len(target_encoder.classes_) == 2 and len(np.unique(y_test)) == 2:

    y_probability = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_probability)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 5))
    plt.plot(
        fpr, tpr,
        label=f"ROC Curve (AUC = {roc_auc:.3f})"
    )
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{GRAPH_FOLDER}/08_roc_curve.png", dpi=300)
    plt.close()

    print("\nROC AUC Score:", round(roc_auc, 4))
    print("ROC Thresholds:", thresholds)

else:
    print("\nROC curve skipped: binary classes are required.")

# ============================================================
# 14. FINAL RESULTS AND CONCLUSION
# ============================================================

print("\n" + "=" * 65)
print(" FINAL PROJECT RESULTS")
print("=" * 65)

print("Total Patient Records:", len(df))
print("Total Features Used:", X.shape[1])
print("Machine Learning Algorithm: Random Forest Classifier")
print(f"Model Accuracy: {accuracy * 100:.2f}%")

print("\nPROJECT CONCLUSION:")
print("1. Healthcare data was successfully analysed.")
print("2. Patient health patterns were explored.")
print("3. Data visualizations were generated.")
print("4. A Random Forest classification model was trained.")
print("5. Model performance was evaluated.")

print("\nAll available graphs saved in:", GRAPH_FOLDER)
print("Model metrics saved in: model_metrics.csv")
print("\nPROJECT EXECUTION COMPLETED SUCCESSFULLY!")
print("=" * 65)
