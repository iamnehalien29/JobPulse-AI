
import pandas as pd

df = pd.read_csv(
    "data/raw/indian_tech_career_intelligence_2026.csv"
)

print("========== DATASET QUALITY REPORT ==========")

# 1. Duplicate records
print("\n1. DUPLICATE RECORDS")
print(df.duplicated().sum())

# 2. Missing values
print("\n2. MISSING VALUES")
print(df.isna().sum().sort_values(ascending=False).head(15))

# 3. Job categories
print("\n3. JOB CATEGORIES")
print(df["job_category"].value_counts().head(15))

# 4. Experience levels
print("\n4. EXPERIENCE LEVELS")
print(df["experience_level"].value_counts(dropna=False))

# 5. Employment types
print("\n5. EMPLOYMENT TYPES")
print(df["employment_type"].value_counts(dropna=False))

# 6. Salary by experience
print("\n6. SALARY BY EXPERIENCE")
print(
    df.groupby("experience_level")[
        ["salary_minimum", "salary_maximum"]
    ].median().round(0)
)

# 7. Intern salary and experience
print("\n7. INTERNSHIP DATA")
interns = df[
    df["job_title"].str.contains("intern", case=False, na=False)
]

print("Internship records:", len(interns))
print(interns["experience_level"].value_counts(dropna=False))
print(interns["experience_required"].value_counts(dropna=False))

# 8. Job description diversity
print("\n8. JOB DESCRIPTION DIVERSITY")
print("Unique descriptions:", df["job_description"].nunique())
print("Total descriptions:", len(df))

# 9. Salary period investigation
print("\n9. SALARY PERIOD")
print("Salary-related columns:")
print([
    col for col in df.columns
    if any(word in col.lower() for word in
           ["salary", "pay", "compensation", "period", "frequency"])
])

print("\n========== REPORT COMPLETE ==========")

