# Clinical & Education Statistical EDA Analytics

Exploratory data analysis, SQL risk-stratification, biological anomaly imputation, and **SciPy hypothesis testing** across **2,793 real records** (`heart.csv`, `diabetes.csv`, `StudentsPerformance.csv`) with a **live interactive Chart.js dashboard**.

- **Live Dashboard:** https://rutvigautami.github.io/Statistical-EDA-Analytics/

## Pipeline & Files

- `sql/eda_queries.sql` — SQLite risk-bucket and cohort aggregations across clinical and exam tables
- `src/run_eda.py` — Cleans impossible zero values in `diabetes.csv` via group medians, runs **Welch's t-test** & **Mann-Whitney U** hypothesis tests (`scipy.stats`), generates Seaborn heatmaps & boxplots (`reports/`), and exports `docs/summary.json`
- `docs/index.html` — Live dashboard visualizing KPIs, hypothesis test `p`-values, and cross-segment distributions

## Run Locally

```bash
pip install pandas numpy scipy matplotlib seaborn
python src/run_eda.py
```
