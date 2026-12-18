
import pandas as pd

df = pd.read_csv(
    "data/raw/indian_tech_career_intelligence_2026.csv"
)

print("========== DEEP DATA VALIDATION ==========")

# 1. Experience vs employment type
print("\n1. EXPERIENCE vs EMPLOYMENT TYPE")
print(pd.crosstab(
    df["experience_level"],
    df["employment_type"]
))

# 2. Job title vs employment type
print("\n2. JOB TITLE vs EMPLOYMENT TYPE")
print(pd.crosstab(
    df["job_title"],
    df["employment_type"]
).head(20))

# 3. Company distribution
print("\n3. COMPANY DISTRIBUTION")
print("Unique companies:", df["company_name"].nunique())
print(df["company_name"].value_counts().head(15))

# 4. Source platform distribution
print("\n4. SOURCE PLATFORMS")
print(df["source_platform"].value_counts())

# 5. Salary by employment type
print("\n5. SALARY BY EMPLOYMENT TYPE")
print(df.groupby("employment_type")[
    ["salary_minimum", "salary_maximum", "stipend_amount"]
].median())

# 6. Salary by job category
print("\n6. SALARY BY JOB CATEGORY")
print(df.groupby("job_category")[
    ["salary_minimum", "salary_maximum"]
].median().round(0))

# 7. Technical domain distribution
print("\n7. TECHNICAL DOMAINS")
print(df["technical_domain"].value_counts().head(20))

# 8. Posting dates
print("\n8. POSTING DATE DISTRIBUTION")
print("Unique dates:", df["posted_date"].nunique())
print(df["posted_date"].value_counts().head(10))

# 9. Internship title consistency
print("\n9. INTERNSHIP TITLE CONSISTENCY")
intern_titles = df["job_title"].str.contains(
    "intern", case=False, na=False
)

print(pd.crosstab(
    intern_titles,
    df["employment_type"]
))

print("\n========== VALIDATION COMPLETE ==========")
