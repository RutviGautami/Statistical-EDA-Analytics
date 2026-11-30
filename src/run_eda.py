"""Statistical Exploratory Data Analysis & Hypothesis Testing Pipeline
Datasets:
  1. heart.csv (1,025 patients)
  2. diabetes.csv (768 patients — biological zero-value imputation)
  3. StudentsPerformance.csv (1,000 students)
Runs SQLite analytics, SciPy hypothesis tests, Seaborn charts, and writes docs/summary.json.
"""

import json
import os
import sqlite3
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    reports_dir = os.path.join(base_dir, "reports")
    docs_dir = os.path.join(base_dir, "docs")
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(docs_dir, exist_ok=True)

    heart = pd.read_csv(os.path.join(data_dir, "heart.csv"))
    diabetes = pd.read_csv(os.path.join(data_dir, "diabetes.csv"))
    students = pd.read_csv(os.path.join(data_dir, "StudentsPerformance.csv"))

    # Data Cleaning: replace biologically impossible 0s in Glucose, BloodPressure, SkinThickness, Insulin, BMI
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    missing_zeros_fixed = int((diabetes[zero_cols] == 0).sum().sum())
    diabetes_clean = diabetes.copy()
    for col in zero_cols:
        diabetes_clean[col] = diabetes_clean[col].replace(0, np.nan)
        diabetes_clean[col] = diabetes_clean[col].fillna(
            diabetes_clean.groupby("Outcome")[col].transform("median")
        )

    students["total_avg"] = students[["math score", "reading score", "writing score"]].mean(axis=1)

    db_path = os.path.join(data_dir, "analytics.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    with sqlite3.connect(db_path) as conn:
        heart.to_sql("heart", conn, index=False)
        diabetes_clean.to_sql("diabetes_clean", conn, index=False)
        students.to_sql("students", conn, index=False)

        age_band_df = pd.read_sql_query(
            """
            SELECT CASE WHEN age < 45 THEN 'Under 45'
                        WHEN age BETWEEN 45 AND 59 THEN '45 to 59'
                        ELSE '60+' END AS age_band,
                   COUNT(*) AS patients,
                   ROUND(AVG(trestbps), 1) AS avg_bp,
                   ROUND(AVG(chol), 1) AS avg_chol,
                   ROUND(AVG(thalach), 1) AS avg_max_hr,
                   ROUND(AVG(target) * 100.0, 2) AS heart_disease_pct
            FROM heart GROUP BY age_band ORDER BY age_band;
            """,
            conn,
        )
        cp_df = pd.read_sql_query(
            """
            SELECT cp AS chest_pain_type,
                   COUNT(*) AS cases,
                   ROUND(AVG(target) * 100.0, 2) AS positive_rate_pct
            FROM heart GROUP BY cp ORDER BY cp;
            """,
            conn,
        )
        gluc_df = pd.read_sql_query(
            """
            SELECT CASE WHEN Glucose < 100 THEN 'Normal (<100)'
                        WHEN Glucose BETWEEN 100 AND 125 THEN 'Prediabetic (100-125)'
                        ELSE 'High (126+)' END AS glucose_band,
                   COUNT(*) AS patients,
                   ROUND(AVG(BMI), 1) AS avg_bmi,
                   ROUND(AVG(CASE WHEN Outcome = 'Diabetic' THEN 100.0 ELSE 0.0 END), 2) AS diabetic_pct
            FROM diabetes_clean GROUP BY glucose_band ORDER BY diabetic_pct DESC;
            """,
            conn,
        )
        prep_df = pd.read_sql_query(
            """
            SELECT "test preparation course" AS test_prep,
                   lunch,
                   COUNT(*) AS students,
                   ROUND(AVG("math score"), 2) AS avg_math,
                   ROUND(AVG("reading score"), 2) AS avg_reading,
                   ROUND(AVG("writing score"), 2) AS avg_writing
            FROM students
            GROUP BY "test preparation course", lunch
            ORDER BY avg_math DESC;
            """,
            conn,
        )

    # SciPy Hypothesis Tests
    # 1. Diabetes: Glucose difference (Diabetic vs Non Diabetic) - Welch's t-test
    g_diab = diabetes_clean.loc[diabetes_clean["Outcome"] == "Diabetic", "Glucose"]
    g_nondiab = diabetes_clean.loc[diabetes_clean["Outcome"] != "Diabetic", "Glucose"]
    t_gluc, p_gluc = stats.ttest_ind(g_diab, g_nondiab, equal_var=False)

    # 2. Heart Disease: Max Heart Rate (thalach) positive vs negative - Mann-Whitney U
    hr_pos = heart.loc[heart["target"] == 1, "thalach"]
    hr_neg = heart.loc[heart["target"] == 0, "thalach"]
    u_hr, p_hr = stats.mannwhitneyu(hr_pos, hr_neg)

    # 3. Students: Test preparation effect on overall score - Welch's t-test
    s_done = students.loc[students["test preparation course"] == "completed", "total_avg"]
    s_none = students.loc[students["test preparation course"] == "none", "total_avg"]
    t_prep, p_prep = stats.ttest_ind(s_done, s_none, equal_var=False)

    # Visual Reports
    sns.set_theme(style="darkgrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    corr = heart[["age", "trestbps", "chol", "thalach", "oldpeak", "target"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdPu", ax=ax)
    ax.set_title("Cardiovascular Clinical Correlations (n=1,025)")
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "heart_correlation_heatmap.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=students, x="test preparation course", y="total_avg", hue="lunch", palette="Set2", ax=ax)
    ax.set_title("Student Composite Exam Score by Test Prep & Lunch Access (n=1,000)")
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "students_prep_boxplot.png"), dpi=150)
    plt.close()

    summary = {
        "kpis": {
            "total_records_analyzed": int(len(heart) + len(diabetes_clean) + len(students)),
            "heart_disease_prevalence_pct": round(float(heart["target"].mean() * 100), 2),
            "diabetes_prevalence_pct": round(float((diabetes_clean["Outcome"] == "Diabetic").mean() * 100), 2),
            "zero_anomalies_imputed": missing_zeros_fixed,
            "test_prep_score_uplift": round(float(s_done.mean() - s_none.mean()), 2),
        },
        "hypothesis_tests": [
            {
                "study": "Diabetes Glucose vs. Diagnosis",
                "test": "Welch's t-test",
                "metric_comparison": f"Diabetic mean {g_diab.mean():.1f} vs Non-Diabetic {g_nondiab.mean():.1f} mg/dL",
                "stat": round(float(t_gluc), 2),
                "p_value": f"{p_gluc:.2e}",
                "significant": bool(p_gluc < 0.05),
            },
            {
                "study": "Heart Disease vs. Max Heart Rate (thalach)",
                "test": "Mann-Whitney U",
                "metric_comparison": f"Positive median {hr_pos.median():.0f} vs Negative {hr_neg.median():.0f} bpm",
                "stat": round(float(u_hr), 1),
                "p_value": f"{p_hr:.2e}",
                "significant": bool(p_hr < 0.05),
            },
            {
                "study": "Student Test Preparation Uplift",
                "test": "Welch's t-test",
                "metric_comparison": f"Completed avg {s_done.mean():.1f} vs None {s_none.mean():.1f} (+{s_done.mean() - s_none.mean():.1f} pts)",
                "stat": round(float(t_prep), 2),
                "p_value": f"{p_prep:.2e}",
                "significant": bool(p_prep < 0.05),
            },
        ],
        "heart_age_bands": age_band_df.to_dict(orient="records"),
        "heart_chest_pain": cp_df.to_dict(orient="records"),
        "diabetes_glucose_bands": gluc_df.to_dict(orient="records"),
        "student_prep_groups": prep_df.to_dict(orient="records"),
    }

    with open(os.path.join(docs_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Statistical EDA KPIs:", json.dumps(summary["kpis"], indent=2))
    print("Hypothesis Tests:\n", pd.DataFrame(summary["hypothesis_tests"]).to_string(index=False))


if __name__ == "__main__":
    main()
