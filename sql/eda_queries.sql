-- 1. Cardiovascular Target Rate by Chest Pain Type (cp) & Age Band
SELECT
    CASE
        WHEN age < 45 THEN 'Under 45'
        WHEN age BETWEEN 45 AND 59 THEN '45 to 59'
        ELSE '60+'
    END AS age_band,
    COUNT(*) AS patients,
    ROUND(AVG(trestbps), 1) AS avg_resting_bp,
    ROUND(AVG(chol), 1) AS avg_cholesterol,
    ROUND(AVG(thalach), 1) AS avg_max_hr,
    ROUND(AVG(target) * 100.0, 2) AS heart_disease_rate_pct
FROM heart
GROUP BY age_band
ORDER BY age_band;

-- 2. Chest Pain Type (cp) Risk Stratification
SELECT
    cp AS chest_pain_type,
    COUNT(*) AS cases,
    ROUND(AVG(target) * 100.0, 2) AS positive_rate_pct,
    ROUND(AVG(thalach), 1) AS avg_max_hr
FROM heart
GROUP BY cp
ORDER BY positive_rate_pct DESC;

-- 3. Diabetes Prevalence Across BMI & Glucose Risk Buckets
SELECT
    CASE
        WHEN Glucose < 100 THEN 'Normal (<100)'
        WHEN Glucose BETWEEN 100 AND 125 THEN 'Prediabetic (100-125)'
        ELSE 'High (126+)'
    END AS glucose_band,
    COUNT(*) AS patients,
    ROUND(AVG(BMI), 1) AS avg_bmi,
    ROUND(AVG(CASE WHEN Outcome = 'Diabetic' THEN 100.0 ELSE 0.0 END), 2) AS diabetic_pct
FROM diabetes_clean
GROUP BY glucose_band
ORDER BY diabetic_pct DESC;

-- 4. Student Exam Score Impact by Test Prep & Lunch Type
SELECT
    "test preparation course" AS test_prep,
    lunch,
    COUNT(*) AS students,
    ROUND(AVG("math score"), 2) AS avg_math,
    ROUND(AVG("reading score"), 2) AS avg_reading,
    ROUND(AVG("writing score"), 2) AS avg_writing
FROM students
GROUP BY "test preparation course", lunch
ORDER BY avg_math DESC;
