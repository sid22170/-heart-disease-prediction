# Data Science & Machine Learning Projects

A collection of exploratory data analysis (EDA), statistical hypothesis testing, and machine learning preprocessing projects implemented in Python using Jupyter Notebooks.

---

## ?? Repository Structure

```text
+-- heart.csv               # Heart disease clinical dataset
+-- heart.ipynb             # Heart disease EDA & feature preprocessing notebook
+-- insurance.csv           # Medical insurance cost dataset
+-- insurance.ipynb         # Insurance cost analysis & statistical feature selection notebook
+-- requirements.txt        # Python package dependencies
+-- .gitignore              # Git ignore rules
+-- README.md               # Project documentation
```

---

## ?? Projects Overview

### 1. Heart Disease Exploratory Data Analysis & Preprocessing (`heart.ipynb`)

- **Dataset**: `heart.csv` containing patient demographic and clinical diagnostic measurements (e.g., `Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `FastingBS`, `MaxHR`, `ExerciseAngina`, `Oldpeak`, `ST_Slope`).
- **Key Workflow**:
  - In-depth Exploratory Data Analysis (EDA) evaluating key cardiac risk factors.
  - Visualizing distributions, correlations, and relationships using Seaborn and Matplotlib.
  - Categorical feature encoding for machine learning readiness.
  - Feature normalization and standardization with `sklearn.preprocessing.StandardScaler` across numerical features (`Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`).

---

### 2. Medical Insurance Cost Analysis & Statistical Feature Selection (`insurance.ipynb`)

- **Dataset**: `insurance.csv` capturing individual demographic and lifestyle factors (`age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`).
- **Key Workflow**:
  - EDA uncovering the primary drivers of healthcare charges (e.g., smoking status, BMI, age).
  - Feature engineering: BMI categorization (Normal, Overweight, Obese) and one-hot encoding of categorical variables.
  - Scaling continuous variables (`age`, `bmi`, `children`) via `StandardScaler`.
  - **Statistical Hypothesis Testing & Feature Selection**:
    - **Pearson Correlation**: Quantifying linear association of features with target `charges`.
    - **Chi-Square Test of Independence (`chi2_contingency`)**: Testing categorical features against binned healthcare charges with significance level $\alpha = 0.05$ to objectively accept or drop features.
    - Export of curated `final_df` ready for predictive regression modeling.

---

## ??? Tech Stack & Dependencies

- **Language**: Python 3.9+
- **Data Manipulation**: [NumPy](https://numpy.org/), [Pandas](https://pandas.pydata.org/)
- **Data Visualization**: [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/)
- **Machine Learning & Preprocessing**: [scikit-learn](https://scikit-learn.org/)
- **Statistical Computing**: [SciPy](https://scipy.org/)
- **Environment**: [Jupyter Notebook](https://jupyter.org/)

---

## ?? Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/sid22170/ML-projects.git
cd ML-projects
```

### 2. Create and activate a virtual environment (optional but recommended)
```bash
python -m venv .venv

# On Windows (PowerShell):
.venv\Scripts\Activate.ps1

# On macOS/Linux:
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook
```bash
jupyter notebook
```
Open either `heart.ipynb` or `insurance.ipynb` in the browser interface and run the cells sequentially.

---

## ?? Author

- **GitHub**: [@sid22170](https://github.com/sid22170)
