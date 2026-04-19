# Heart disease prediction (UCI Cleveland)

**Repository:** [https://github.com/ahmedali05252001/heart-disease-prediction](https://github.com/ahmedali05252001/heart-disease-prediction)

Projekti përmban një **Jupyter notebook** që ngarkon të dhënat **Cleveland** nga UCI, kontrollon cilësinë e të dhënave, ndërton një **`Pipeline` scikit-learn** (imputim + skalim + one-hot) që **fitet vetëm në train**, dhe vlerëson një **klasifikues bazë** (regresion logjistik) për **parashikim binar** të pranisë së sëmundjes sipas përkufizimit të mëposhtëm.

This repository is an **educational tabular ML** baseline: **binary classification** on the UCI **Heart Disease** (Cleveland processed file). It is **not** a clinical decision support system.

---

## Dataset (what we use)

- **Source:** UCI Machine Learning Repository — *Heart Disease*: [Heart Disease (UCI)](https://archive.ics.uci.edu/ml/datasets/heart+disease).
- **File used in code:** `processed.cleveland.data` (downloaded over HTTPS in the notebook).
- **Rows:** 303 (typical for this file); missing values appear as `?` in the raw file and are read as **NaN** via `pandas.read_csv(..., na_values=["?"])`.
- **Original target column:** `num` with values **0–4** (angiographic disease severity / labels in the UCI description).
- **Binary target used here:** `has_disease = 1` if `num > 0`, else `0` (any disease vs none). This matches a common coursework definition; document it if your instructor expects a different mapping.
- **Predictor columns (13):** `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal` — see UCI attribute documentation for clinical meaning.

---

## Tools & stack (pinned)

Install: `python -m pip install -r requirements.txt`

| Package | Version (pinned) | Role |
|---------|------------------|------|
| **Python** | 3.10+ recommended | runtime |
| **pandas** | 2.2.3 | loading, tables, EDA |
| **numpy** | 2.1.3 | numerics |
| **scikit-learn** | 1.5.2 | imputation, preprocessing, `Pipeline`, `LogisticRegression`, metrics |
| **matplotlib** | 3.9.2 | plots |
| **seaborn** | 0.13.2 | heatmap / bar styling |
| **ipykernel** / **notebook** | 6.29.5 / 7.2.2 | run the `.ipynb` |

---

## What the notebook does (pipeline order)

File: `notebooks/heart_disease_prediction.ipynb`.

1. **Load** Cleveland CSV from UCI (no local file required if HTTPS works).
2. **Profile:** `shape`, `dtypes`, `describe`.
3. **Quality checks:** missing-value counts; **drop duplicate rows** if any.
4. **Labeling:** build binary `y` from `num`; plot **class balance**.
5. **EDA heatmap:** Pearson correlation on **numeric** predictors (visualization on the pre-split table).
6. **Split:** `train_test_split` **80/20**, `random_state=42`, **`stratify=y`**.
7. **Modeling `Pipeline` (train-only fitting for preprocessing):**
   - Numeric columns: `SimpleImputer(strategy="median")` + `StandardScaler`.
   - Categorical columns (integer-coded in UCI): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.
   - Classifier: `LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42)`.
8. **Evaluation (held-out test):** accuracy, ROC-AUC, `classification_report`, confusion matrix, ROC curve.

**Why `Pipeline`:** all preprocessing statistics are learned from **training data only**; the test set is only **transformed** and scored — this avoids **leakage** for grading and for honest reporting.

---

## Repository layout

```
notebooks/heart_disease_prediction.ipynb   # main deliverable
requirements.txt                           # dependency pins
.gitignore                                   # venv, checkpoints, optional local data/
tools/build_notebook.py                     # regenerates the notebook JSON (optional)
```

---

## How to run locally

```bash
cd heart_disease_prediction
python -m venv .venv
.\.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate       # macOS / Linux
python -m pip install -r requirements.txt
```

Open `notebooks/heart_disease_prediction.ipynb` and run **Run All**.

If UCI is blocked on your network, download `processed.cleveland.data` manually, place it under `data/`, and change the first load cell to read the local path.

---

## Methodology notes (for reports)

- **Small sample (N≈303):** metrics vary with the split; for stronger evidence, extend the notebook with **k-fold cross-validation** (not included here by default).
- **Clinical validity:** coefficients are **not** interpreted as causal medical effects without domain expertise and study design beyond this toy baseline.
- **Citation:** cite the UCI dataset and the original clinical publications referenced by UCI in any coursework report.

---

## License

Educational / coursework use. Respect UCI / data-use norms and cite sources.
