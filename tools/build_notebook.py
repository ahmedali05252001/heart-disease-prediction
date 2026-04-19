"""Emit notebooks/heart_disease_prediction.ipynb."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "heart_disease_prediction.ipynb"
OUT.parent.mkdir(parents=True, exist_ok=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.split("\n")]}


def code(text: str) -> dict:
    lines = text.split("\n")
    src = [line + "\n" for line in lines[:-1]] + ([lines[-1] + "\n"] if lines else [])
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


cells = [
    md(
        "# Heart disease prediction (UCI Cleveland)\n\n"
        "This notebook loads the **Cleveland** heart disease subset from the UCI repository, performs **tabular preprocessing** "
        "(missing values, duplicates, column types), builds a **scikit-learn `Pipeline`** that **fits only on train**, "
        "and trains a **baseline classifier** (logistic regression) for **binary** presence of heart disease.\n\n"
        "**Target definition:** `num` (UCI label) is mapped to `has_disease = 1` if `num > 0`, else `0` (angiographic disease presence).\n"
    ),
    code(
        "from __future__ import annotations\n\n"
        "from pathlib import Path\n\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import seaborn as sns\n"
        "from sklearn.compose import ColumnTransformer\n"
        "from sklearn.impute import SimpleImputer\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.metrics import (\n"
        "    ConfusionMatrixDisplay,\n"
        "    RocCurveDisplay,\n"
        "    accuracy_score,\n"
        "    classification_report,\n"
        "    roc_auc_score,\n"
        ")\n"
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.pipeline import Pipeline\n"
        "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n\n"
        "sns.set_theme(style=\"whitegrid\", context=\"talk\")\n"
        "plt.rcParams[\"figure.figsize\"] = (9, 5)\n\n"
        "DATA_DIR = Path(\"data\")\n"
        "DATA_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "UCI_CLEVELAND = (\n"
        "    \"https://archive.ics.uci.edu/ml/machine-learning-databases/\"\n"
        "    \"heart-disease/processed.cleveland.data\"\n"
        ")\n\n"
        "COLS = [\n"
        "    \"age\",\n"
        "    \"sex\",\n"
        "    \"cp\",\n"
        "    \"trestbps\",\n"
        "    \"chol\",\n"
        "    \"fbs\",\n"
        "    \"restecg\",\n"
        "    \"thalach\",\n"
        "    \"exang\",\n"
        "    \"oldpeak\",\n"
        "    \"slope\",\n"
        "    \"ca\",\n"
        "    \"thal\",\n"
        "    \"num\",\n"
        "]\n\n"
        "raw = pd.read_csv(UCI_CLEVELAND, header=None, names=COLS, na_values=[\"?\"])\n"
        "raw.head()"
    ),
    md("## 1) Basic info — shape, dtypes, statistical summary"),
    code(
        "print(\"Shape:\", raw.shape)\n"
        "print(\"\\nDtypes:\")\n"
        "print(raw.dtypes)\n"
        "raw.describe(include=\"all\").T"
    ),
    md("## 2) Missing values and duplicate rows"),
    code(
        "missing = raw.isna().sum().sort_values(ascending=False)\n"
        "print(\"Missing per column:\")\n"
        "display(missing[missing > 0])\n"
        "print(\"Total missing cells:\", int(missing.sum()))\n\n"
        "dupes = raw.duplicated().sum()\n"
        "print(\"Duplicate rows:\", int(dupes))\n"
        "df = raw.loc[~raw.duplicated()].reset_index(drop=True)\n"
        "print(\"Shape after dropping duplicates:\", df.shape)"
    ),
    md(
        "## 3) Target for binary classification\n\n"
        "UCI `num` is ordinal (0–4). For a standard **binary** prediction task, we use **any disease** vs **none**.\n"
    ),
    code(
        "y = (df[\"num\"] > 0).astype(int)\n"
        "X = df.drop(columns=[\"num\"])\n\n"
        "vc = y.value_counts().rename_axis(\"has_disease\").reset_index(name=\"count\")\n"
        "vc[\"percent\"] = (vc[\"count\"] / vc[\"count\"].sum() * 100).round(2)\n"
        "display(vc)\n\n"
        "fig, ax = plt.subplots()\n"
        "sns.barplot(data=vc, x=\"has_disease\", y=\"count\", hue=\"has_disease\", ax=ax, legend=False, palette=\"Set2\")\n"
        "ax.set_title(\"Class balance — heart disease (Cleveland)\")\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    md(
        "## 4) Exploratory correlation heatmap (numeric columns only)\n\n"
        "Uses the **pre-split** table for visualization only. Modeling decisions below are **fit on train** inside `Pipeline`.\n"
    ),
    code(
        "num_only = X.select_dtypes(include=[np.number]).columns.tolist()\n"
        "corr = X[num_only].corr(method=\"pearson\")\n"
        "fig, ax = plt.subplots(figsize=(10, 8))\n"
        "sns.heatmap(corr, annot=False, cmap=\"vlag\", center=0, ax=ax)\n"
        "ax.set_title(\"EDA — Pearson correlation (numeric predictors)\")\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    md("## 5) Train / test split (stratified)"),
    code(
        "X_train, X_test, y_train, y_test = train_test_split(\n"
        "    X,\n"
        "    y,\n"
        "    test_size=0.2,\n"
        "    random_state=42,\n"
        "    stratify=y,\n"
        ")\n"
        "print(X_train.shape, X_test.shape)"
    ),
    md(
        "## 6) Preprocessing + model — `ColumnTransformer` + `Pipeline`\n\n"
        "- **Numeric columns:** median imputation (for missing values such as `ca` / `thal`), then `StandardScaler`.\n"
        "- **Categorical columns (integer-coded in UCI):** most-frequent imputation, then `OneHotEncoder`.\n"
        "- **Classifier:** `LogisticRegression` with increased `max_iter` for stable convergence.\n\n"
        "Everything is wrapped in one `Pipeline` so **no statistics are fit on the test set**.\n"
    ),
    code(
        "numeric_features = [\"age\", \"trestbps\", \"chol\", \"thalach\", \"oldpeak\"]\n"
        "categorical_features = [\"sex\", \"cp\", \"fbs\", \"restecg\", \"exang\", \"slope\", \"ca\", \"thal\"]\n\n"
        "numeric_transformer = Pipeline(\n"
        "    steps=[\n"
        "        (\"imputer\", SimpleImputer(strategy=\"median\")),\n"
        "        (\"scaler\", StandardScaler()),\n"
        "    ]\n"
        ")\n\n"
        "categorical_transformer = Pipeline(\n"
        "    steps=[\n"
        "        (\"imputer\", SimpleImputer(strategy=\"most_frequent\")),\n"
        "        (\n"
        "            \"onehot\",\n"
        "            OneHotEncoder(handle_unknown=\"ignore\", sparse_output=False),\n"
        "        ),\n"
        "    ]\n"
        ")\n\n"
        "preprocessor = ColumnTransformer(\n"
        "    transformers=[\n"
        "        (\"num\", numeric_transformer, numeric_features),\n"
        "        (\"cat\", categorical_transformer, categorical_features),\n"
        "    ]\n"
        ")\n\n"
        "clf = Pipeline(\n"
        "    steps=[\n"
        "        (\"prep\", preprocessor),\n"
        "        (\n"
        "            \"model\",\n"
        "            LogisticRegression(max_iter=5000, class_weight=\"balanced\", random_state=42),\n"
        "        ),\n"
        "    ]\n"
        ")\n\n"
        "clf.fit(X_train, y_train)\n"
        "print(\"Fitted pipeline:\", clf)"
    ),
    md("## 7) Evaluation on the held-out test set"),
    code(
        "y_pred = clf.predict(X_test)\n"
        "y_proba = clf.predict_proba(X_test)[:, 1]\n\n"
        "print(\"Accuracy:\", round(accuracy_score(y_test, y_pred), 4))\n"
        "print(\"ROC-AUC:\", round(roc_auc_score(y_test, y_proba), 4))\n"
        "print(\"\\nClassification report:\")\n"
        "print(classification_report(y_test, y_pred, digits=3))"
    ),
    code(
        "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
        "ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=axes[0], cmap=\"Blues\", colorbar=False)\n"
        "axes[0].set_title(\"Confusion matrix (test)\")\n"
        "RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[1])\n"
        "axes[1].set_title(\"ROC curve (test)\")\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    md(
        "## 8) Notes for reports / grading\n\n"
        "- **Small dataset (~303 rows):** metrics fluctuate with `random_state` and split ratio; optionally repeat with **cross-validation**.\n"
        "- **Clinical use:** this is an **educational baseline**, not a medical device.\n"
        "- **Citation:** cite the UCI Heart Disease dataset and original clinical sources in any write-up.\n"
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "cells": cells,
}

OUT.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print("Wrote", OUT)
