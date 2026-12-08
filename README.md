# OA Risk Marker Grouping for Early Screening (SIH26004)

Groups osteoarthritis patients by their risk-marker signatures using unsupervised learning (K-Means).
Four pages: **Overview**, **Dataset & Preprocessing**, **Clustering**, **Results**.

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```

## Your data
The app uses **only your real dataset**. It never generates patient data.

- Either upload your CSV in the sidebar, **or** save it as `dataset.csv` next to `app.py`.
- One row per patient. Numeric marker columns (for example age, bmi, ctx2, comp, il6, crp, ha, womac_pain, jsw).
- Optional `progressed` column (0/1) = observed outcome. It is **never** used for clustering,
  only to check the groups afterwards. If it is missing, outcome checks are simply skipped.
- Optional `age` column enables the age-band baseline comparison.
- Rows with a missing marker value are removed (nothing is filled in).

## What the app shows
- K-Means groups on standardised markers, k chosen in the sidebar
- PCA plot of the groups
- Evaluation: silhouette score, cluster stability (bootstrap ARI), outcome separation, age-band baseline

Groups are statistical patterns, not diagnoses, and the app does not predict disease progression.
The 3D knee on the Overview page is a general illustration of Kellgren-Lawrence grades, not patient data.

The dark theme lives in `.streamlit/config.toml`.
