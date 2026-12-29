# Student Performance Analysis & Peer Tutoring Evaluation

**An end-to-end educational data analysis and machine learning project using Python.**

This project explores changes in students' mathematics performance between **August and February**, including study habits, parental education, phone-use routines, and participation in peer tutoring. It demonstrates a reproducible workflow from data generation and cleaning to exploratory data analysis (EDA), visualization, classification, and model export.

> **Important:** All student records are **synthetic**, generated for demonstration. The relationships and improvement patterns are intentionally simulated. Results are **not empirical evidence** that peer tutoring, study methods, parental education, or phone restrictions cause changes in achievement.

## Project goals

1. Compare mathematics scores in August and February for the same students.
2. Describe how daily study hours and study methods change over time.
3. Explore associations with parental education and avoiding phone use during the first two hours at home.
4. Compare score improvements among peer tutors, students receiving tutoring, and students not receiving tutoring.
5. Train and compare five classification models to predict **baseline support needs** from August characteristics.
6. Export datasets, summaries, charts, and a demonstration classifier.

## Dataset

The script generates **60 fictional students** with a fixed random seed (`SEED = 23`), split into three groups:

| Group | Students | Description |
|---|---:|---|
| Peer tutor | 20 | Students assigned higher August scores who act as tutors |
| Tutoring received | 20 | Students needing support who receive peer tutoring |
| No tutoring | 20 | Students needing support who do not receive peer tutoring |

Each student has the same `Student_ID` in both months. Mathematics scores are on a **0–20** scale. The dataset contains:

- `Student_ID`, `Student_Name` (fictional identifiers)
- `Mother_Education`, `Father_Education`
- `Math_Score`
- `Study_Hours` (daily)
- `Study_Method`: `Practice first` or `Memorize then practice`
- `Phone_Free_First_2h`: whether the student avoids phone use during the first two hours at home
- February-only fields: `Group`, `Received_Tutoring`, `Tutoring_Sessions`

The code creates **paired August and February observations**, then joins them by `Student_ID`. `Improvement` is calculated as:

`Improvement = Math_Score_feb - Math_Score_aug`

**Data generation caveat:** Score gains are sampled from different ranges by group on purpose. Thus, the simulated group differences are built into the data-generation process, not discovered evidence.

## Technologies

- Python 3
- NumPy and Pandas for data processing
- Matplotlib and Seaborn for charts
- Scikit-learn for preprocessing, model training, and evaluation
- Joblib for saving the demonstration model
- OpenPyXL for Excel export

## Project workflow

### 1. Generate and validate data

`create_data()` generates August and February tables. `prepare()` checks unique IDs and missing values, merges the tables one-to-one, and calculates changes in scores and study hours.

### 2. Exploratory data analysis

`analysis()` reports:

- Average August and February mathematics scores
- Average score improvement by tutoring group
- Mean February score by each parent's education level
- Mean February score by study method and phone-use habit
- Correlations between numerical variables

These are **descriptive associations**, not causal estimates.

### 3. Visualization

`plots()` saves five PNG charts:

| File | Chart |
|---|---|
| `01_scores.png` | Mean mathematics scores in August and February |
| `02_peer_tutoring.png` | Mean score improvement by group |
| `03_study_hours.png` | February study hours versus mathematics score |
| `04_group_boxplot.png` | Improvement distributions for students needing support |
| `05_correlations.png` | Correlation heatmap |

### 4. Machine learning

`machine_learning()` builds a **binary classification** target:

- `1`: August mathematics score **below 15** (needs support in this demonstration)
- `0`: August mathematics score **15 or above**

Predictors include **only August study habits and parental education**. The August score itself and February outcomes are excluded from the predictors to avoid direct target leakage.

Categorical variables are one-hot encoded, and numerical variables are imputed and scaled through a Scikit-learn `Pipeline`.

The models are:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Random Forest
5. AdaBoost

The data is split into **70% training and 30% testing**, stratified by class. Evaluation metrics include accuracy, precision, recall, and F1-score.

**Note:** This is a small synthetic dataset. The code selects the highest test-set F1 model as a *demonstration* and saves it, but this is **not** an unbiased model-selection or performance-estimation procedure. Real research should use cross-validation or a separate validation set and an untouched final test set.

## Installation

Clone your repository (replace the placeholder with your actual GitHub URL):

```bash
git clone https://github.com/YOUR_USERNAME/student-performance-analysis.git
cd student-performance-analysis
```

Install dependencies:

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn joblib openpyxl
```

## Run the project

Place `student_performance.py` in the project directory and run:

```bash
python student_performance.py
```

**No external dataset download is required.** The script creates synthetic data automatically and writes outputs to an `outputs/` directory.

## Project structure

```text
student-performance-analysis/
├── README.md
├── student_performance.py
└── outputs/                 # Generated when the script runs
    ├── synthetic_student_data.xlsx
    ├── group_summary.csv
    ├── model_results.csv
    ├── 01_scores.png
    ├── 02_peer_tutoring.png
    ├── 03_study_hours.png
    ├── 04_group_boxplot.png
    ├── 05_correlations.png
    └── demo_classifier.joblib
```

## Example results

One reproducible run of the supplied script produced the following **synthetic** classification results:

| Model | Accuracy | F1-score |
|---|---:|---:|
| Decision Tree | 0.722 | 0.828 |
| Logistic Regression | 0.667 | 0.800 |
| AdaBoost | 0.611 | 0.720 |
| Random Forest | 0.500 | 0.667 |
| KNN | 0.500 | 0.609 |

These values are for a single train/test split and should **not** be interpreted as expected performance on real students.

## Interpreting the results responsibly

- **Correlation is not causation.** A higher average gain among tutored students does not establish that tutoring caused the gain.
- The data-generation process intentionally assigns different score-gain distributions to groups.
- Changes in study hours, study method, and phone habits occur at the same time as tutoring, so effects cannot be isolated here.
- Parental education is sensitive contextual information and should not be used to label students' ability or justify exclusion from educational opportunities.
- A model trained on synthetic records must **not** be used for actual student placement, grading, or interventions.

## Suggested future improvements

- Collect appropriately consented, de-identified real observations with school approval.
- Define clear educational outcomes and a fair comparison design before collecting data.
- Add more subjects and repeated assessment points.
- Use confidence intervals and statistical models that adjust for baseline scores.
- Evaluate predictive models with cross-validation, class-specific metrics, and an independent test set.
- Examine fairness, data quality, and privacy before considering any practical use.
- Create a Streamlit dashboard for exploring aggregate, non-identifying results.

## Privacy and ethics

This repository uses **fictional student names and records only**. Do not upload identifiable student data, family details, or raw school records to a public repository. Real-world collection and use require appropriate permissions, secure storage, and privacy safeguards.

## Author

Developed as a portfolio project to demonstrate **Python, EDA, visualization, and machine learning** applied to an educational question.

---

**Disclaimer:** Educational demonstration only. No causal or clinical/educational decision-making claims are made.
