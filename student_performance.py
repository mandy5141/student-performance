"""
Student Performance Analysis & Peer Tutoring Evaluation

This project demonstrates:
1. Synthetic student data generation
2. Data preprocessing with Pandas
3. Numerical analysis with NumPy
4. Exploratory Data Analysis (EDA)
5. Visualization with Matplotlib and Seaborn
6. Machine Learning classification
7. Model evaluation and saving

IMPORTANT:
All student data are synthetic.
Results must not be interpreted as causal evidence.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

SEED = 23

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


# ============================================================
# 3. GENERATE SYNTHETIC STUDENT DATA
# ============================================================

def create_data(n=60):

    """
    Generate synthetic student records for August and February.

    Groups:
    - Peer tutor
    - Tutoring received
    - No tutoring
    """

    rng = np.random.default_rng(SEED)

    education_levels = [
        "Primary",
        "Middle school",
        "Diploma",
        "University"
    ]

    study_methods = [
        "Practice first",
        "Memorize then practice"
    ]

    august_rows = []
    february_rows = []

    for i in range(n):

        student_id = f"S{i + 1:03d}"
        student_name = f"Student {i + 1:02d}"

        # Assign student group
        if i < n // 3:
            group = "Peer tutor"

        elif i < 2 * n // 3:
            group = "Tutoring received"

        else:
            group = "No tutoring"

        # Initial mathematics score
        if group == "Peer tutor":
            pre_score = int(rng.integers(15, 20))
        else:
            pre_score = int(rng.integers(7, 13))

        # Initial study habits
        study_hours = round(
            float(rng.uniform(0.5, 2.5)),
            1
        )

        study_method = str(
            rng.choice(study_methods)
        )

        phone_free = bool(
            rng.integers(0, 2)
        )

        # Parental education
        mother_education = str(
            rng.choice(education_levels)
        )

        father_education = str(
            rng.choice(education_levels)
        )

        # Tutoring sessions
        if group == "Tutoring received":
            tutoring_sessions = int(
                rng.integers(5, 10)
            )
        else:
            tutoring_sessions = 0

        # Synthetic improvement
        # These values are intentionally simulated.
        if group == "Peer tutor":

            improvement = int(
                rng.choice([0, 1, 1, 2])
            )

        elif group == "Tutoring received":

            improvement = int(
                rng.integers(2, 6)
            )

        else:

            improvement = int(
                rng.integers(0, 4)
            )

        post_score = min(
            20,
            pre_score + improvement
        )

        # February study habits
        new_study_hours = round(
            study_hours
            + float(rng.choice([0, 0.3, 0.5, 0.8, 1.0])),
            1
        )

        if i % 4 != 0:
            new_study_method = "Practice first"
        else:
            new_study_method = study_method

        if i % 5 != 0:
            new_phone_free = True
        else:
            new_phone_free = phone_free

        # Common student information
        common_info = {
            "Student_ID": student_id,
            "Student_Name": student_name,
            "Mother_Education": mother_education,
            "Father_Education": father_education
        }

        # August dataset
        august_rows.append({
            **common_info,
            "Math_Score": pre_score,
            "Study_Hours": study_hours,
            "Study_Method": study_method,
            "Phone_Free_First_2h": phone_free
        })

        # February dataset
        february_rows.append({
            **common_info,
            "Math_Score": post_score,
            "Study_Hours": new_study_hours,
            "Study_Method": new_study_method,
            "Phone_Free_First_2h": new_phone_free,
            "Group": group,
            "Received_Tutoring": (
                group == "Tutoring received"
            ),
            "Tutoring_Sessions": tutoring_sessions
        })

    august = pd.DataFrame(august_rows)
    february = pd.DataFrame(february_rows)

    return august, february


# ============================================================
# 4. DATA PREPROCESSING
# ============================================================

def prepare_data(august, february):

    print("\n========== DATA PREPROCESSING ==========")

    # Check duplicate student IDs
    print(
        "August duplicates:",
        august["Student_ID"].duplicated().sum()
    )

    print(
        "February duplicates:",
        february["Student_ID"].duplicated().sum()
    )

    # Check missing values
    print(
        "August missing values:",
        august.isna().sum().sum()
    )

    print(
        "February missing values:",
        february.isna().sum().sum()
    )

    # Merge datasets
    df = august.merge(
        february,
        on="Student_ID",
        suffixes=("_aug", "_feb"),
        validate="one_to_one"
    )

    # Calculate score improvement
    df["Improvement"] = (
        df["Math_Score_feb"]
        - df["Math_Score_aug"]
    )

    # Calculate study hours change
    df["Study_Hours_Change"] = (
        df["Study_Hours_feb"]
        - df["Study_Hours_aug"]
    )

    print("\nMerged dataset shape:", df.shape)

    return df


# ============================================================
# 5. EXPLORATORY DATA ANALYSIS
# ============================================================

def exploratory_analysis(df):

    print("\n========== EXPLORATORY DATA ANALYSIS ==========")

    # Average scores
    august_mean = df["Math_Score_aug"].mean()
    february_mean = df["Math_Score_feb"].mean()

    print("\nAverage August score:", round(august_mean, 2))
    print("Average February score:", round(february_mean, 2))

    # Average improvement
    average_improvement = np.mean(
        df["Improvement"]
    )

    print(
        "Average improvement:",
        round(average_improvement, 2)
    )

    # Study hours
    print(
        "\nAverage August study hours:",
        round(df["Study_Hours_aug"].mean(), 2)
    )

    print(
        "Average February study hours:",
        round(df["Study_Hours_feb"].mean(), 2)
    )

    # Group comparison
    print("\n========== GROUP IMPROVEMENT ==========")

    group_results = df.groupby("Group")[
        "Improvement"
    ].agg(["count", "mean", "median"])

    print(group_results.round(2))

    # Mother's education
    print("\n========== MOTHER EDUCATION ==========")

    mother_results = df.groupby(
        "Mother_Education_aug"
    )["Math_Score_feb"].agg(["count", "mean"])

    print(mother_results.round(2))

    # Father's education
    print("\n========== FATHER EDUCATION ==========")

    father_results = df.groupby(
        "Father_Education_aug"
    )["Math_Score_feb"].agg(["count", "mean"])

    print(father_results.round(2))

    # Study method
    print("\n========== STUDY METHOD ==========")

    method_results = df.groupby(
        "Study_Method_feb"
    )["Math_Score_feb"].agg(["count", "mean"])

    print(method_results.round(2))

    # Mobile phone habits
    print("\n========== MOBILE PHONE HABITS ==========")

    mobile_results = df.groupby(
        "Phone_Free_First_2h_feb"
    )["Math_Score_feb"].agg(["count", "mean"])

    print(mobile_results.round(2))

    # Correlation analysis
    print("\n========== CORRELATION ==========")

    numeric_columns = [
        "Math_Score_aug",
        "Math_Score_feb",
        "Improvement",
        "Study_Hours_aug",
        "Study_Hours_feb",
        "Study_Hours_Change",
        "Tutoring_Sessions"
    ]

    correlation = df[numeric_columns].corr()

    print(correlation.round(2))

    # Save results
    group_results.to_csv(
        OUTPUT_DIR / "group_summary.csv"
    )

    return group_results


# ============================================================
# 6. DATA VISUALIZATION
# ============================================================

def create_visualizations(df, group_results):

    print("\n========== CREATING VISUALIZATIONS ==========")

    # --------------------------------------------------------
    # Chart 1: Average Scores
    # --------------------------------------------------------

    plt.figure(figsize=(7, 5))

    average_scores = [
        df["Math_Score_aug"].mean(),
        df["Math_Score_feb"].mean()
    ]

    plt.bar(
        ["August", "February"],
        average_scores,
        color=["steelblue", "seagreen"]
    )

    plt.title("Average Mathematics Scores")
    plt.xlabel("Month")
    plt.ylabel("Average Score")
    plt.ylim(0, 20)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "01_scores.png",
        dpi=160
    )

    plt.close()

    # --------------------------------------------------------
    # Chart 2: Peer Tutoring Comparison
    # --------------------------------------------------------

    group_order = [
        "Peer tutor",
        "Tutoring received",
        "No tutoring"
    ]

    group_means = [
        group_results.loc[group, "mean"]
        for group in group_order
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(
        group_order,
        group_means,
        color="skyblue"
    )

    plt.title("Average Score Improvement by Group")
    plt.xlabel("Student Group")
    plt.ylabel("Average Improvement")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "02_peer_tutoring.png",
        dpi=160
    )

    plt.close()

    # --------------------------------------------------------
    # Chart 3: Study Hours vs Final Score
    # --------------------------------------------------------

    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=df,
        x="Study_Hours_feb",
        y="Math_Score_feb",
        hue="Group"
    )

    plt.title("Study Hours vs Mathematics Score")
    plt.xlabel("Daily Study Hours")
    plt.ylabel("February Score")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "03_study_hours.png",
        dpi=160
    )

    plt.close()

    # --------------------------------------------------------
    # Chart 4: Boxplot
    # --------------------------------------------------------

    support_students = df[
        df["Group"] != "Peer tutor"
    ]

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=support_students,
        x="Group",
        y="Improvement",
        order=[
            "Tutoring received",
            "No tutoring"
        ],
        color="skyblue"
    )

    plt.title("Improvement by Peer Tutoring")
    plt.xlabel("Student Group")
    plt.ylabel("Score Improvement")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "04_group_boxplot.png",
        dpi=160
    )

    plt.close()

    # --------------------------------------------------------
    # Chart 5: Correlation Heatmap
    # --------------------------------------------------------

    correlation_data = df[[
        "Math_Score_aug",
        "Math_Score_feb",
        "Study_Hours_aug",
        "Study_Hours_feb",
        "Improvement"
    ]]

    correlation_matrix = correlation_data.corr()

    plt.figure(figsize=(9, 6))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        fmt=".2f"
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "05_correlations.png",
        dpi=160
    )

    plt.close()

    print("All charts saved successfully.")


# ============================================================
# 7. MACHINE LEARNING
# ============================================================

def machine_learning(df):

    print("\n========== MACHINE LEARNING ==========")

    # Predict baseline support needs.
    # Only August features are used.

    feature_columns = [
        "Mother_Education_aug",
        "Father_Education_aug",
        "Study_Hours_aug",
        "Study_Method_aug",
        "Phone_Free_First_2h_aug"
    ]

    X = df[feature_columns].copy()

    # 1 = Needs support
    # 0 = Does not need support
    y = (
        df["Math_Score_aug"] < 15
    ).astype(int)

    # Identify categorical columns
    categorical_columns = X.select_dtypes(
        include=["object", "bool"]
    ).columns.tolist()

    numerical_columns = [
        column
        for column in feature_columns
        if column not in categorical_columns
    ]

    # Preprocessing
    preprocessor = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        ),
        (
            "numerical",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                (
                    "scaler",
                    StandardScaler()
                )
            ]),
            numerical_columns
        )
    ])

    # Split dataset
    train_x, test_x, train_y, test_y = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    # Machine learning models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=SEED
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=3
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=3,
            random_state=SEED
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=SEED
        ),

        "AdaBoost": AdaBoostClassifier(
            random_state=SEED
        )
    }

    results = []
    trained_models = {}

    # Train and evaluate models
    for model_name, estimator in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])

        pipeline.fit(train_x, train_y)

        predictions = pipeline.predict(test_x)

        accuracy = accuracy_score(
            test_y,
            predictions
        )

        precision = precision_score(
            test_y,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            test_y,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            test_y,
            predictions,
            zero_division=0
        )

        results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1
        })

        trained_models[model_name] = pipeline

    # Create results dataframe
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1",
        ascending=False
    )

    print("\nModel Comparison:")
    print(results_df.round(3))

    # Save results
    results_df.to_csv(
        OUTPUT_DIR / "model_results.csv",
        index=False
    )

    # Select best model for demonstration
    best_model_name = results_df.iloc[0]["Model"]

    best_model = trained_models[
        best_model_name
    ]

    # Save model
    joblib.dump(
        best_model,
        OUTPUT_DIR / "demo_classifier.joblib"
    )

    print("\nBest demonstration model:", best_model_name)

    print(
        "Note: Model selection is based on a small "
        "synthetic test set and is not suitable "
        "for real educational decisions."
    )


# ============================================================
# 8. MAIN PROGRAM
# ============================================================

def main():

    print("=" * 60)
    print("STUDENT PERFORMANCE ANALYSIS")
    print("AND PEER TUTORING EVALUATION")
    print("=" * 60)

    # Step 1: Generate data
    august, february = create_data(n=60)

    print("\nAugust dataset:", august.shape)
    print("February dataset:", february.shape)

    # Step 2: Data preprocessing
    df = prepare_data(
        august,
        february
    )

    # Step 3: Save datasets
    with pd.ExcelWriter(
        OUTPUT_DIR / "synthetic_student_data.xlsx",
        engine="openpyxl"
    ) as writer:

        august.to_excel(
            writer,
            sheet_name="August",
            index=False
        )

        february.to_excel(
            writer,
            sheet_name="February",
            index=False
        )

        df.to_excel(
            writer,
            sheet_name="Comparison",
            index=False
        )

    # Step 4: Exploratory analysis
    group_results = exploratory_analysis(df)

    # Step 5: Visualization
    create_visualizations(
        df,
        group_results
    )

    # Step 6: Machine learning
    machine_learning(df)

    print("\n" + "=" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nOutput directory:")
    print(OUTPUT_DIR.resolve())

    print(
        "\nWARNING: All student data are synthetic. "
        "No causal conclusions can be drawn."
    )


# ============================================================
# 9. RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()