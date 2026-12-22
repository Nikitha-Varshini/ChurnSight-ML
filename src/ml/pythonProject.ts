import JSZip from 'jszip';

export interface ProjectFile {
  path: string;
  folder: string;
  language: 'python' | 'text' | 'markdown' | 'json' | 'gitignore';
  description: string;
  content: string;
}

const NOTEBOOK_CONTENT = JSON.stringify(
  {
    cells: [
      {
        cell_type: 'markdown',
        metadata: {},
        source: [
          '# Customer Churn Prediction and Analysis System\n',
          '\n',
          'This Jupyter Notebook covers all 6 development phases using the **IBM Telco Customer Churn** dataset (~7,043 records).\n',
          '\n',
          '1. Setup & Data Collection\n',
          '2. Data Cleaning & Preprocessing\n',
          '3. Exploratory Data Analysis (EDA)\n',
          '4. Machine Learning Model Training\n',
          '5. Model Testing & Evaluation\n',
          '6. Saving the Best Model Pipeline with Joblib\n',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          '# Phase 1: Import libraries and load the dataset\n',
          'import os, sys\n',
          'sys.path.append(os.path.abspath(".."))\n',
          '\n',
          'import pandas as pd\n',
          'import numpy as np\n',
          'import matplotlib.pyplot as plt\n',
          'import seaborn as sns\n',
          '\n',
          'from src.config import DATASET_PATH, TARGET_COL, ID_COL, RANDOM_STATE, TEST_SIZE\n',
          'from src.preprocessing import load_and_clean_data, split_features_target, build_preprocessor\n',
          '\n',
          'sns.set_theme(style="whitegrid")\n',
          'df_raw = pd.read_csv(DATASET_PATH)\n',
          'print("Dataset Shape:", df_raw.shape)\n',
          'df_raw.head()\n',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          '# Phase 2: Inspect missing values, duplicates, and clean the data\n',
          'print("Missing values (raw):")\n',
          'print(df_raw.isnull().sum()[df_raw.isnull().sum() > 0])\n',
          'print("Blank TotalCharges strings:", (df_raw["TotalCharges"].astype(str).str.strip() == "").sum())\n',
          'print("Duplicate rows:", df_raw.duplicated().sum())\n',
          '\n',
          'df = load_and_clean_data()\n',
          'print("\\nCleaned Shape:", df.shape)\n',
          'print(df[TARGET_COL].value_counts(normalize=True).mul(100).round(2))\n',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          '# Phase 3: Exploratory Data Analysis\n',
          'fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))\n',
          '\n',
          'sns.countplot(data=df, x=TARGET_COL, ax=axes[0], palette=["#0F766E", "#BE123C"])\n',
          'axes[0].set_title("Customer Churn Distribution")\n',
          '\n',
          'sns.countplot(data=df, x="Contract", hue=TARGET_COL, ax=axes[1], palette=["#0F766E", "#BE123C"])\n',
          'axes[1].set_title("Churn by Contract Type")\n',
          'axes[1].tick_params(axis="x", rotation=15)\n',
          '\n',
          'sns.histplot(data=df, x="tenure", hue=TARGET_COL, bins=24, kde=True, ax=axes[2], palette=["#0F766E", "#BE123C"])\n',
          'axes[2].set_title("Tenure Distribution by Churn")\n',
          '\n',
          'plt.tight_layout()\n',
          'plt.show()\n',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          '# Monthly Charges boxplot & Numeric Correlation Heatmap\n',
          'fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))\n',
          '\n',
          'sns.boxplot(data=df, x=TARGET_COL, y="MonthlyCharges", ax=axes[0], palette=["#0F766E", "#BE123C"])\n',
          'axes[0].set_title("Monthly Charges by Churn Status")\n',
          '\n',
          'num_df = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]].copy()\n',
          'num_df["Churn_Binary"] = (df[TARGET_COL] == "Yes").astype(int)\n',
          'sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1])\n',
          'axes[1].set_title("Feature Correlation Matrix")\n',
          '\n',
          'plt.tight_layout()\n',
          'plt.show()\n',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          '# Phase 4 & 5: Train & Evaluate Models (zero data leakage via Pipeline)\n',
          'from sklearn.model_selection import train_test_split\n',
          'from sklearn.pipeline import Pipeline\n',
          'from sklearn.linear_model import LogisticRegression\n',
          'from sklearn.tree import DecisionTreeClassifier\n',
          'from sklearn.ensemble import RandomForestClassifier\n',
          'from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay\n',
          '\n',
          'X, y = split_features_target(df)\n',
          'X_train, X_test, y_train, y_test = train_test_split(\n',
          '    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE\n',
          ')\n',
          '\n',
          'models = {\n',
          '    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),\n',
          '    "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_split=20, min_samples_leaf=8, random_state=RANDOM_STATE),\n',
          '    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1),\n',
          '}\n',
          '\n',
          'results = []\n',
          'fitted = {}\n',
          'for name, clf in models.items():\n',
          '    pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])\n',
          '    pipe.fit(X_train, y_train)\n',
          '    y_pred = pipe.predict(X_test)\n',
          '    y_prob = pipe.predict_proba(X_test)[:, 1]\n',
          '    fitted[name] = (pipe, y_pred, y_prob)\n',
          '    results.append({\n',
          '        "Model": name,\n',
          '        "Accuracy": round(accuracy_score(y_test, y_pred), 4),\n',
          '        "Precision": round(precision_score(y_test, y_pred), 4),\n',
          '        "Recall": round(recall_score(y_test, y_pred), 4),\n',
          '        "F1-Score": round(f1_score(y_test, y_pred), 4),\n',
          '        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),\n',
          '    })\n',
          '\n',
          'results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False)\n',
          'results_df\n',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          '# Plot Confusion Matrix for the top-performing model\n',
          'best_name = results_df.iloc[0]["Model"]\n',
          'best_pipe, best_pred, best_prob = fitted[best_name]\n',
          'print(f"Best model selected: {best_name}")\n',
          '\n',
          'cm = confusion_matrix(y_test, best_pred)\n',
          'disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Stay", "Churn"])\n',
          'disp.plot(cmap="Blues")\n',
          'plt.title(f"Confusion Matrix — {best_name}")\n',
          'plt.show()\n',
        ],
      },
      {
        cell_type: 'markdown',
        metadata: {},
        source: [
          '## Next Step\n',
          'Run `python -m src.train` from the project root folder to export the trained model (`models/best_churn_model.joblib`), evaluation metrics (`models/metrics.json`), and EDA screenshots automatically.\n',
          'Then launch the interactive web application with:\n',
          '```bash\n',
          'streamlit run app.py\n',
          '```\n',
        ],
      },
    ],
    metadata: {
      kernelspec: {
        display_name: 'Python 3',
        language: 'python',
        name: 'python3',
      },
      language_info: {
        name: 'python',
        version: '3.11.0',
      },
    },
    nbformat: 4,
    nbformat_minor: 5,
  },
  null,
  2
);

export const PYTHON_PROJECT_FILES: ProjectFile[] = [
  {
    path: 'requirements.txt',
    folder: '/',
    language: 'text',
    description: 'Exact Python dependencies required to run training, EDA, notebooks, and Streamlit app.',
    content: `pandas>=2.1.0
numpy>=1.26.0
scikit-learn>=1.4.0
matplotlib>=3.8.0
seaborn>=0.13.0
streamlit>=1.32.0
joblib>=1.3.2
jupyter>=1.0.0
`,
  },
  {
    path: '.gitignore',
    folder: '/',
    language: 'gitignore',
    description: 'Prevents committing virtual environments, cache files, and temporary artifacts to GitHub.',
    content: `# Virtual environments
venv/
.venv/
env/

# Python cache
__pycache__/
*.py[cod]
*$py.class

# Jupyter checkpoints
.ipynb_checkpoints/

# Environment variables & OS files
.env
.DS_Store
Thumbs.db
`,
  },
  {
    path: 'src/__init__.py',
    folder: 'src',
    language: 'python',
    description: 'Marks src as a Python package so imports work reliably on Windows, macOS, and Linux.',
    content: `"""Customer Churn Prediction and Analysis System source package."""
`,
  },
  {
    path: 'src/config.py',
    folder: 'src',
    language: 'python',
    description: 'Centralized paths, feature lists, dataset URL, and reproducible random seed.',
    content: `"""Central configuration for the Customer Churn Prediction project."""

from pathlib import Path

# Base project directory (Customer_Churn_Prediction/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Directories
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

# Key file paths
DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATASET_PATH = DATASET_DIR / "Telco-Customer-Churn.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_churn_model.joblib"
ALL_MODELS_PATH = MODELS_DIR / "all_models.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Modeling constants
RANDOM_STATE = 42
TEST_SIZE = 0.20
ID_COL = "customerID"
TARGET_COL = "Churn"

# Feature groups (used identically in training AND Streamlit prediction)
NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_INPUT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def ensure_directories() -> None:
    """Create required project folders if they do not exist."""
    for folder in (DATASET_DIR, MODELS_DIR, SCREENSHOTS_DIR, NOTEBOOKS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
`,
  },
  {
    path: 'src/preprocessing.py',
    folder: 'src',
    language: 'python',
    description: 'Dataset download helper, cleaning logic, and zero-leakage scikit-learn ColumnTransformer.',
    content: `"""Data loading, cleaning, and scikit-learn preprocessing pipeline."""

from typing import Tuple
import urllib.request

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_INPUT_FEATURES,
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    DATASET_URL,
    ID_COL,
    NUMERIC_FEATURES,
    TARGET_COL,
    ensure_directories,
)


def download_dataset_if_missing() -> None:
    """Download the IBM Telco dataset locally if it is not already present."""
    ensure_directories()
    if not DATASET_PATH.exists():
        print(f"Downloading dataset from {DATASET_URL} ...")
        urllib.request.urlretrieve(DATASET_URL, DATASET_PATH)
        print(f"Saved dataset to {DATASET_PATH}")


def inspect_raw_data(df: pd.DataFrame) -> dict:
    """Return a clean summary dictionary of raw data quality checks."""
    blank_total = (df["TotalCharges"].astype(str).str.strip() == "").sum()
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "blank_total_charges": int(blank_total),
        "null_cells": int(df.isnull().sum().sum()),
    }


def load_and_clean_data(auto_download: bool = True) -> pd.DataFrame:
    """Load CSV, drop duplicate/ID columns, and coerce TotalCharges to numeric.

    Note: Missing TotalCharges values are intentionally left as NaN here so
    that median imputation happens strictly inside the scikit-learn Pipeline
    fitted ONLY on the training split (preventing data leakage).
    """
    if auto_download:
        download_dataset_if_missing()

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. "
            "Download Telco-Customer-Churn.csv into the dataset/ folder."
        )

    df = pd.read_csv(DATASET_PATH)
    df = df.drop_duplicates().copy()

    # Remove unique identifier column because it does not generalize
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # Coerce blank spaces in TotalCharges to NaN (handled by SimpleImputer in Pipeline)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Normalize SeniorCitizen to numeric 0/1
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    # Strip whitespace in string columns
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip()

    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate input features (X) from binary target (y: Yes=1, No=0)."""
    X = df[ALL_INPUT_FEATURES].copy()
    y = (df[TARGET_COL] == "Yes").astype(int)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Create the exact preprocessing transformer shared by training & inference."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def normalize_single_customer(raw_input: dict) -> pd.DataFrame:
    """Validate and align one customer dictionary into a single-row DataFrame."""
    data = dict(raw_input)

    # Enforce logical consistency matching the IBM Telco dataset
    if data.get("PhoneService") == "No":
        data["MultipleLines"] = "No phone service"
    elif data.get("MultipleLines") == "No phone service":
        data["MultipleLines"] = "No"

    internet_addons = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    if data.get("InternetService") == "No":
        for col in internet_addons:
            data[col] = "No internet service"
    else:
        for col in internet_addons:
            if data.get(col) == "No internet service":
                data[col] = "No"

    # Safe numeric coercion
    data["SeniorCitizen"] = int(data.get("SeniorCitizen", 0))
    data["tenure"] = max(0, int(data.get("tenure", 0)))
    data["MonthlyCharges"] = max(0.0, float(data.get("MonthlyCharges", 0.0)))

    total_val = data.get("TotalCharges", np.nan)
    data["TotalCharges"] = np.nan if total_val in (None, "") else max(0.0, float(total_val))

    row = {col: data.get(col) for col in ALL_INPUT_FEATURES}
    return pd.DataFrame([row])
`,
  },
  {
    path: 'src/train.py',
    folder: 'src',
    language: 'python',
    description: 'Trains Logistic Regression, Decision Tree, and Random Forest; logs real metrics and saves the best model with Joblib.',
    content: `"""Train, evaluate, compare, and persist churn prediction ML models."""

import json
import time
from typing import Dict, Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    ALL_MODELS_PATH,
    BEST_MODEL_PATH,
    METRICS_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    ensure_directories,
)
from src.preprocessing import (
    build_preprocessor,
    inspect_raw_data,
    load_and_clean_data,
    split_features_target,
)
import pandas as pd
from src.config import DATASET_PATH


def get_feature_importance(pipeline: Pipeline, top_n: int = 12) -> list:
    """Extract normalized top feature importances or absolute coefficients."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    try:
        names = list(preprocessor.get_feature_names_out())
    except Exception:
        return []

    if hasattr(classifier, "feature_importances_"):
        raw_vals = np.abs(classifier.feature_importances_)
        directions = ["neutral"] * len(raw_vals)
    elif hasattr(classifier, "coef_"):
        coefs = classifier.coef_[0]
        raw_vals = np.abs(coefs)
        directions = ["churn" if c > 0 else "retain" for c in coefs]
    else:
        return []

    total = raw_vals.sum() or 1.0
    items = [
        {
            "feature": name.replace("num__", "").replace("cat__", ""),
            "importance": float(val / total),
            "direction": direction,
        }
        for name, val, direction in zip(names, raw_vals, directions)
    ]
    items.sort(key=lambda item: item["importance"], reverse=True)
    return items[:top_n]


def train_and_evaluate() -> Dict[str, Any]:
    """Run the full training, evaluation, and model selection workflow."""
    ensure_directories()
    df = load_and_clean_data(auto_download=True)
    raw_df = pd.read_csv(DATASET_PATH)
    data_audit = inspect_raw_data(raw_df)

    X, y = split_features_target(df)

    # Stratified 80/20 split preserves churn class ratio in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    model_specs = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=20,
            min_samples_leaf=8,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    trained_pipelines: Dict[str, Pipeline] = {}
    evaluation_results: Dict[str, Dict[str, Any]] = {}

    print("\\n=== Training Customer Churn Models ===")
    print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")

    for name, classifier in model_specs.items():
        start = time.perf_counter()
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(X_train, y_train)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]

        metrics = {
            "model_name": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "train_time_ms": elapsed_ms,
            "top_features": get_feature_importance(pipeline, top_n=12),
        }

        trained_pipelines[name] = pipeline
        evaluation_results[name] = metrics

        print(
            f"- {name:20s} | Acc: {metrics['accuracy']:.4f} | "
            f"Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1_score']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}"
        )

    # Select best model objectively by balanced F1-Score (55%) + ROC-AUC (45%)
    best_model_name = max(
        evaluation_results,
        key=lambda m: evaluation_results[m]["f1_score"] * 0.55
        + evaluation_results[m]["roc_auc"] * 0.45,
    )
    best_pipeline = trained_pipelines[best_model_name]

    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    joblib.dump(trained_pipelines, ALL_MODELS_PATH)

    summary = {
        "best_model": best_model_name,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "data_audit": data_audit,
        "models": evaluation_results,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\\nBest model selected: {best_model_name}")
    print(f"Saved best pipeline -> {BEST_MODEL_PATH}")
    print(f"Saved all pipelines -> {ALL_MODELS_PATH}")
    print(f"Saved metrics JSON  -> {METRICS_PATH}")
    return summary


if __name__ == "__main__":
    train_and_evaluate()
`,
  },
  {
    path: 'src/predict.py',
    folder: 'src',
    language: 'python',
    description: 'Loads saved Joblib model pipeline, predicts churn probability, and builds retention recommendations.',
    content: `"""Inference helper for single-customer churn prediction."""

from typing import Dict, List, Tuple
import joblib
import pandas as pd

from src.config import ALL_MODELS_PATH, BEST_MODEL_PATH
from src.preprocessing import normalize_single_customer


def load_best_model():
    """Load the best trained scikit-learn Pipeline saved via Joblib."""
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {BEST_MODEL_PATH}. "
            "Run 'python -m src.train' first."
        )
    return joblib.load(BEST_MODEL_PATH)


def load_all_models() -> Dict[str, object]:
    """Load all three trained model pipelines if available."""
    if not ALL_MODELS_PATH.exists():
        raise FileNotFoundError(
            f"Saved models not found at {ALL_MODELS_PATH}. "
            "Run 'python -m src.train' first."
        )
    return joblib.load(ALL_MODELS_PATH)


def generate_retention_recommendations(customer: dict, risk_tier: str) -> List[str]:
    """Return practical, actionable retention suggestions based on customer profile."""
    tips: List[str] = []

    if customer.get("Contract") == "Month-to-month":
        tips.append(
            "Offer a 10–15% loyalty discount to upgrade from Month-to-month to a 1-year or 2-year plan."
        )
    if customer.get("PaymentMethod") == "Electronic check":
        tips.append(
            "Provide a one-time $10–$20 bill credit for switching to automatic bank transfer or credit card autopay."
        )
    if customer.get("InternetService") != "No" and (
        customer.get("OnlineSecurity") == "No" or customer.get("TechSupport") == "No"
    ):
        tips.append(
            "Bundle a complimentary 3-month trial of Online Security and Tech Support to increase service value."
        )
    if int(customer.get("tenure", 0)) <= 6:
        tips.append(
            "Schedule a proactive 90-day onboarding check-in to resolve setup or billing questions early."
        )
    if float(customer.get("MonthlyCharges", 0.0)) >= 80:
        tips.append(
            "Review plan pricing and offer a right-sized bundle so perceived value matches monthly charges."
        )

    if not tips:
        if risk_tier == "Low Risk":
            tips.append("Recognize customer loyalty with a referral reward or optional service upgrade.")
        else:
            tips.append("Send a short satisfaction survey ahead of the next billing renewal cycle.")

    return tips[:4]


def predict_churn(customer_input: dict, model=None) -> Tuple[dict, pd.DataFrame]:
    """Run churn prediction for a single customer using the trained Pipeline."""
    pipeline = model if model is not None else load_best_model()
    input_df = normalize_single_customer(customer_input)

    prediction = int(pipeline.predict(input_df)[0])
    probability = float(pipeline.predict_proba(input_df)[0][1])

    if probability >= 0.65:
        risk_tier = "High Risk"
    elif probability >= 0.35:
        risk_tier = "Moderate Risk"
    else:
        risk_tier = "Low Risk"

    recommendations = generate_retention_recommendations(
        input_df.iloc[0].to_dict(), risk_tier
    )

    result = {
        "will_churn": bool(prediction == 1),
        "label": "Likely to Churn" if prediction == 1 else "Likely to Stay",
        "churn_probability": round(probability, 4),
        "retention_probability": round(1.0 - probability, 4),
        "risk_tier": risk_tier,
        "recommendations": recommendations,
    }
    return result, input_df
`,
  },
  {
    path: 'src/eda.py',
    folder: 'src',
    language: 'python',
    description: 'Generates high-resolution Matplotlib & Seaborn charts saved into screenshots/.',
    content: `"""Generate Exploratory Data Analysis (EDA) charts and save to screenshots/."""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import METRICS_PATH, SCREENSHOTS_DIR, TARGET_COL, ensure_directories
from src.preprocessing import load_and_clean_data

PALETTE = {"No": "#0F766E", "Yes": "#BE123C"}


def generate_all_charts() -> None:
    """Save core EDA and model evaluation figures for reports & presentations."""
    ensure_directories()
    sns.set_theme(style="whitegrid", font_scale=1.05)
    df = load_and_clean_data(auto_download=True)

    # 1. Churn Distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df[TARGET_COL].value_counts()
    bars = ax.bar(counts.index, counts.values, color=[PALETTE[k] for k in counts.index], width=0.55)
    for bar, count in zip(bars, counts.values):
        pct = count / len(df) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, count + 80, f"{count:,}\\n({pct:.1f}%)", ha="center", fontweight="bold")
    ax.set_title("Customer Churn Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Churn Status")
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "01_churn_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Churn by Contract Type
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.countplot(data=df, x="Contract", hue=TARGET_COL, palette=PALETTE, ax=ax)
    ax.set_title("Churn Rate by Contract Type", fontsize=14, fontweight="bold")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Customers")
    fig.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "02_churn_by_contract.png", dpi=150)
    plt.close(fig)

    # 3. Monthly Charges Distribution
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(data=df, x="MonthlyCharges", hue=TARGET_COL, kde=True, bins=30, palette=PALETTE, ax=ax)
    ax.set_title("Monthly Charges Distribution by Churn", fontsize=14, fontweight="bold")
    ax.set_xlabel("Monthly Charges ($)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "03_monthly_charges.png", dpi=150)
    plt.close(fig)

    # 4. Tenure Distribution
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(data=df, x="tenure", hue=TARGET_COL, kde=True, bins=24, palette=PALETTE, ax=ax)
    ax.set_title("Customer Tenure (Months) by Churn", fontsize=14, fontweight="bold")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "04_tenure_analysis.png", dpi=150)
    plt.close(fig)

    # 5. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(7, 5.5))
    corr_df = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]].copy()
    corr_df["Churn_Binary"] = (df[TARGET_COL] == "Yes").astype(int)
    sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Numeric Feature Correlation Matrix", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "05_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 6. Model Comparison Chart (if models have been trained)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)
        model_names = list(metrics_data["models"].keys())
        f1s = [metrics_data["models"][m]["f1_score"] for m in model_names]
        accs = [metrics_data["models"][m]["accuracy"] for m in model_names]
        aucs = [metrics_data["models"][m]["roc_auc"] for m in model_names]

        x = range(len(model_names))
        width = 0.25
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.bar([i - width for i in x], accs, width=width, label="Accuracy", color="#0F172A")
        ax.bar(x, f1s, width=width, label="F1-Score", color="#0F766E")
        ax.bar([i + width for i in x], aucs, width=width, label="ROC-AUC", color="#64748B")
        ax.set_xticks(list(x))
        ax.set_xticklabels(model_names)
        ax.set_ylim(0, 1.0)
        ax.set_title("Machine Learning Model Performance Comparison", fontsize=14, fontweight="bold")
        ax.set_ylabel("Score")
        ax.legend()
        fig.tight_layout()
        fig.savefig(SCREENSHOTS_DIR / "06_model_comparison.png", dpi=150)
        plt.close(fig)

    print(f"Saved EDA charts to {SCREENSHOTS_DIR}")


if __name__ == "__main__":
    generate_all_charts()
`,
  },
  {
    path: 'app.py',
    folder: '/',
    language: 'python',
    description: 'Complete multi-page Streamlit web application with Dashboard, Prediction Form, Analytics, and Model Info.',
    content: `"""Streamlit Web Application: Customer Churn Prediction & Analysis System."""

import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import BEST_MODEL_PATH, METRICS_PATH
from src.predict import load_best_model, predict_churn
from src.preprocessing import load_and_clean_data

st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHURN_PALETTE = {"No": "#0F766E", "Yes": "#BE123C"}


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_and_clean_data(auto_download=True)


@st.cache_resource
def get_trained_model():
    if not BEST_MODEL_PATH.exists():
        return None
    return load_best_model()


def get_metrics():
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# Sidebar Navigation
st.sidebar.title("ChurnSight ML")
st.sidebar.caption("Telco Customer Retention Analytics")
page = st.sidebar.radio(
    "Navigation",
    [
        "Home Dashboard",
        "Customer Prediction",
        "Analytics & Evaluation",
        "Model Information",
    ],
)

try:
    df = get_dataset()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

model = get_trained_model()
metrics_data = get_metrics()

if model is None or metrics_data is None:
    st.sidebar.warning("Model not trained yet. Run: python -m src.train")

# ---------------------------------------------------------------------------
# PAGE 1: HOME DASHBOARD
# ---------------------------------------------------------------------------
if page == "Home Dashboard":
    st.title("Customer Churn Prediction and Analysis System")
    st.write(
        "Predict whether a telecom customer is likely to leave, explore real churn patterns "
        "across 7,043 IBM Telco records, and compare trained Machine Learning models."
    )

    total_customers = len(df)
    churned_count = int((df["Churn"] == "Yes").sum())
    retained_count = total_customers - churned_count
    churn_rate = churned_count / total_customers * 100
    retention_rate = retained_count / total_customers * 100
    rev_at_risk = df.loc[df["Churn"] == "Yes", "MonthlyCharges"].sum()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned_count:,}", f"{churn_rate:.1f}%", delta_color="inverse")
    col3.metric("Retained Customers", f"{retained_count:,}", f"{retention_rate:.1f}%")
    col4.metric("Monthly Revenue at Risk", f"\${rev_at_risk:,.0f}")

    st.divider()

    left, right = st.columns(2)
    with left:
        st.subheader("Churn Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = df["Churn"].value_counts()
        ax.bar(
            ["Retained (No)", "Churned (Yes)"],
            [counts.get("No", 0), counts.get("Yes", 0)],
            color=["#0F766E", "#BE123C"],
        )
        ax.set_ylabel("Customers")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Churn by Contract Type")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, x="Contract", hue="Churn", palette=CHURN_PALETTE, ax=ax)
        ax.set_xlabel("Contract")
        ax.set_ylabel("Customers")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Sample Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 2: CUSTOMER PREDICTION
# ---------------------------------------------------------------------------
elif page == "Customer Prediction":
    st.title("Customer Churn Prediction")
    st.write("Enter customer details below to estimate churn probability and view retention actions.")

    if model is None:
        st.error("Trained model not found. Please run \`python -m src.train\` in your terminal first.")
        st.stop()

    with st.form("prediction_form"):
        st.subheader("1. Demographics")
        d1, d2, d3, d4 = st.columns(4)
        gender = d1.selectbox("Gender", ["Female", "Male"])
        senior_citizen = d2.selectbox("Senior Citizen", ["No", "Yes"])
        partner = d3.selectbox("Partner", ["No", "Yes"])
        dependents = d4.selectbox("Dependents", ["No", "Yes"])

        st.subheader("2. Subscribed Services")
        s1, s2, s3 = st.columns(3)
        phone_service = s1.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = s2.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = s3.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

        s4, s5, s6 = st.columns(3)
        online_security = s4.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = s5.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = s6.selectbox("Device Protection", ["No", "Yes", "No internet service"])

        s7, s8, s9 = st.columns(3)
        tech_support = s7.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = s8.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = s9.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        st.subheader("3. Account & Billing")
        b1, b2, b3 = st.columns(3)
        tenure = b1.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
        contract = b2.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless_billing = b3.selectbox("Paperless Billing", ["Yes", "No"])

        b4, b5, b6 = st.columns(3)
        payment_method = b4.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = b5.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=79.5, step=0.5)
        total_charges = b6.number_input(
            "Total Charges ($)", min_value=0.0, max_value=15000.0, value=round(tenure * monthly_charges, 2), step=10.0
        )

        submitted = st.form_submit_button("Predict Churn", type="primary", use_container_width=True)

    if submitted:
        customer_payload = {
            "gender": gender,
            "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        try:
            result, _ = predict_churn(customer_payload, model=model)
            st.divider()
            r1, r2, r3 = st.columns(3)
            r1.metric("Prediction Verdict", result["label"])
            r2.metric("Churn Probability", f"{result['churn_probability'] * 100:.1f}%")
            r3.metric("Risk Tier", result["risk_tier"])

            st.progress(result["churn_probability"])

            if result["will_churn"]:
                st.error(
                    f"Alert: This customer is **Likely to Churn** ({result['churn_probability'] * 100:.1f}% risk). "
                    "Proactive retention action is recommended."
                )
            else:
                st.success(
                    f"Good News: This customer is **Likely to Stay** "
                    f"({result['retention_probability'] * 100:.1f}% retention probability)."
                )

            st.subheader("Recommended Retention Actions")
            for idx, tip in enumerate(result["recommendations"], start=1):
                st.write(f"**{idx}.** {tip}")

        except Exception as exc:
            st.error(f"Prediction error: {exc}")

# ---------------------------------------------------------------------------
# PAGE 3: ANALYTICS & EVALUATION
# ---------------------------------------------------------------------------
elif page == "Analytics & Evaluation":
    st.title("Exploratory Analytics & Model Evaluation")

    f1, f2, f3 = st.columns(3)
    contract_filter = f1.multiselect(
        "Filter by Contract", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique())
    )
    internet_filter = f2.multiselect(
        "Filter by Internet Service",
        sorted(df["InternetService"].unique()),
        default=sorted(df["InternetService"].unique()),
    )
    payment_filter = f3.multiselect(
        "Filter by Payment Method",
        sorted(df["PaymentMethod"].unique()),
        default=sorted(df["PaymentMethod"].unique()),
    )

    filtered = df[
        df["Contract"].isin(contract_filter)
        & df["InternetService"].isin(internet_filter)
        & df["PaymentMethod"].isin(payment_filter)
    ]

    if filtered.empty:
        st.warning("No customer records match your selected filters.")
        st.stop()

    st.caption(f"Showing {len(filtered):,} of {len(df):,} records")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Monthly Charges by Churn")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=filtered, x="MonthlyCharges", hue="Churn", bins=25, kde=True, palette=CHURN_PALETTE, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.subheader("Tenure Distribution by Churn")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=filtered, x="tenure", hue="Churn", bins=24, kde=True, palette=CHURN_PALETTE, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Model Performance Comparison")
    if metrics_data is None:
        st.info("Run \`python -m src.train\` to generate model comparison metrics and confusion matrix.")
    else:
        rows = []
        for m_name, m_vals in metrics_data["models"].items():
            rows.append(
                {
                    "Model": m_name,
                    "Accuracy": m_vals["accuracy"],
                    "Precision": m_vals["precision"],
                    "Recall": m_vals["recall"],
                    "F1-Score": m_vals["f1_score"],
                    "ROC-AUC": m_vals["roc_auc"],
                }
            )
        comp_df = pd.DataFrame(rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        selected_model = st.selectbox("Inspect Confusion Matrix", list(metrics_data["models"].keys()))
        cm_dict = metrics_data["models"][selected_model]["confusion_matrix"]
        cm_matrix = [[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]]

        fig, ax = plt.subplots(figsize=(5, 3.8))
        sns.heatmap(
            cm_matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Pred: Stay", "Pred: Churn"],
            yticklabels=["Actual: Stay", "Actual: Churn"],
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix — {selected_model}")
        st.pyplot(fig)
        plt.close(fig)

        st.write(
            f"**Simple Explanation:** On the held-out test set of {metrics_data['test_samples']:,} customers, "
            f"**{selected_model}** correctly identified **{cm_dict['tp']}** churners (True Positives) and "
            f"**{cm_dict['tn']}** loyal customers (True Negatives). It missed **{cm_dict['fn']}** actual "
            f"churners (False Negatives) and raised **{cm_dict['fp']}** false alarms (False Positives)."
        )

# ---------------------------------------------------------------------------
# PAGE 4: MODEL INFORMATION
# ---------------------------------------------------------------------------
elif page == "Model Information":
    st.title("Model Architecture & Documentation")

    st.subheader("Algorithms Compared")
    st.markdown(
        """
1. **Logistic Regression** — Linear probabilistic classifier with L2 regularization. Fast, calibrated, and directly interpretable via feature coefficients.
2. **Decision Tree Classifier** — Rule-based CART tree (\`max_depth=6\`) splitting on Gini impurity. Intuitive if-then structure for explaining decisions.
3. **Random Forest Classifier** — Ensemble of 200 bootstrapped Decision Trees (\`max_depth=10\`) that reduces variance and captures complex interactions.
        """
    )

    st.subheader("How Data Leakage Is Prevented")
    st.write(
        "The dataset is split **before** any imputation, scaling, or encoding. "
        "\`SimpleImputer(strategy='median')\`, \`StandardScaler()\`, and \`OneHotEncoder(handle_unknown='ignore')\` "
        "live inside a single scikit-learn \`Pipeline\` fitted strictly on the 80% training split and saved via Joblib. "
        "The Streamlit web app loads that exact same pipeline for predictions."
    )

    if metrics_data is not None:
        st.subheader(f"Selected Best Model: {metrics_data['best_model']}")
        best = metrics_data["models"][metrics_data["best_model"]]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{best['accuracy']:.2%}")
        m2.metric("Precision", f"{best['precision']:.2%}")
        m3.metric("Recall", f"{best['recall']:.2%}")
        m4.metric("F1-Score", f"{best['f1_score']:.2%}")
        m5.metric("ROC-AUC", f"{best['roc_auc']:.2%}")
    else:
        st.info("Train models with \`python -m src.train\` to populate live evaluation scores here.")
`,
  },
  {
    path: 'notebooks/churn_analysis.ipynb',
    folder: 'notebooks',
    language: 'json',
    description: 'Complete Jupyter Notebook walking through Phases 1–5 with EDA visualizations and model comparison.',
    content: NOTEBOOK_CONTENT,
  },
  {
    path: 'README.md',
    folder: '/',
    language: 'markdown',
    description: 'Complete beginner-friendly project documentation covering installation, execution, architecture, and deployment.',
    content: `# Customer Churn Prediction and Analysis System Using Machine Learning

A complete, production-ready Machine Learning internship project that predicts whether a telecom customer is likely to leave (churn) using the **IBM Telco Customer Churn** dataset (~7,043 records).

## Key Features
- **Zero-Leakage Preprocessing Pipeline**: Uses scikit-learn \`ColumnTransformer\` + \`Pipeline\` with median imputation, \`StandardScaler\`, and \`OneHotEncoder(handle_unknown="ignore")\`.
- **Three ML Models Compared**: Logistic Regression, Decision Tree Classifier, and Random Forest Classifier evaluated on a stratified 80/20 split.
- **Automated Model Selection**: Saves the best pipeline with \`joblib\` and exports real metrics to \`models/metrics.json\`.
- **Interactive Streamlit Web App**: Home Dashboard, Customer Prediction Form (all required fields), Retention Recommendations, Filtered Analytics, Confusion Matrix, and Model Documentation.
- **Exploratory Data Analysis**: Automated Matplotlib & Seaborn charts saved into \`screenshots/\` plus a full Jupyter Notebook.

## Project Structure
\`\`\`
Customer_Churn_Prediction/
├── dataset/
│   └── Telco-Customer-Churn.csv
├── notebooks/
│   └── churn_analysis.ipynb
├── models/
│   ├── best_churn_model.joblib
│   ├── all_models.joblib
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   └── eda.py
├── screenshots/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
\`\`\`

## Quick Start (Windows / VS Code)

### 1. Create and Activate Virtual Environment
\`\`\`powershell
python -m venv venv
venv\\Scripts\\activate
\`\`\`

### 2. Install Dependencies
\`\`\`powershell
pip install -r requirements.txt
\`\`\`

### 3. Train & Save the Machine Learning Models
*(The script automatically downloads the dataset into \`dataset/\` if missing.)*
\`\`\`powershell
python -m src.train
\`\`\`

### 4. Generate EDA Charts
\`\`\`powershell
python -m src.eda
\`\`\`

### 5. Launch the Streamlit Web App
\`\`\`powershell
streamlit run app.py
\`\`\`

## Technologies Used
- Python 3.10+
- Pandas & NumPy
- Scikit-learn
- Matplotlib & Seaborn
- Joblib
- Streamlit
- Jupyter Notebook

## License
MIT License — Built for academic & internship demonstration.
`,
  },
];

export async function downloadPythonProjectZip(): Promise<void> {
  const zip = new JSZip();
  const root = zip.folder('Customer_Churn_Prediction');
  if (!root) return;

  for (const file of PYTHON_PROJECT_FILES) {
    root.file(file.path, file.content);
  }

  // Create placeholder folders with .gitkeep
  root.folder('dataset')?.file('.gitkeep', '');
  root.folder('models')?.file('.gitkeep', '');
  root.folder('screenshots')?.file('.gitkeep', '');

  // Also include the real IBM Telco dataset right inside the zip if reachable!
  try {
    const res = await fetch('/data/Telco-Customer-Churn.csv');
    if (res.ok) {
      const csvText = await res.text();
      root.folder('dataset')?.file('Telco-Customer-Churn.csv', csvText);
    }
  } catch {
    // Silent fallback: src/train.py auto-downloads it if missing
  }

  const blob = await zip.generateAsync({ type: 'blob' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'Customer_Churn_Prediction.zip';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
