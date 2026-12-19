
import pandas as pd

# ==========================================
# 1. LOAD CLEANED DATA
# ==========================================

INPUT_PATH = "data/processed/india_jobs_cleaned.csv"
OUTPUT_PATH = "data/processed/india_jobs_featured.csv"

df = pd.read_csv(INPUT_PATH)

print("Original dataset shape:", df.shape)


# ==========================================
# 2. DATE FEATURES
# ==========================================

df["posted_date"] = pd.to_datetime(
    df["posted_date"],
    errors="coerce"
)

df["posted_year"] = df["posted_date"].dt.year
df["posted_month"] = df["posted_date"].dt.month
df["posted_month_name"] = df["posted_date"].dt.month_name()
df["posted_quarter"] = df["posted_date"].dt.quarter
df["posted_day_name"] = df["posted_date"].dt.day_name()

df["is_weekend"] = (
    df["posted_date"].dt.day_of_week >= 5
)


# ==========================================
# 3. SKILLS FEATURES
# ==========================================

df["skills_count"] = (
    df["skills"]
    .fillna("")
    .apply(
        lambda x: len([
            skill for skill in x.split("|")
            if skill.strip()
        ])
    )
)

df["has_skills"] = df["skills_count"] > 0

df["skills_count_category"] = pd.cut(
    df["skills_count"],
    bins=[-1, 0, 5, 10, 15, float("inf")],
    labels=[
        "No Skills Listed",
        "Low",
        "Medium",
        "High",
        "Very High"
    ]
)


# ==========================================
# 4. EXPERIENCE FEATURES
# ==========================================

df["has_experience_data"] = (
    df["experience_years"].notna()
)

df["experience_category"] = pd.cut(
    df["experience_years"],
    bins=[-1, 2, 5, 10, 15, float("inf")],
    labels=[
        "Entry",
        "Junior",
        "Mid",
        "Senior",
        "Expert"
    ]
)

df["experience_category"] = (
    df["experience_category"]
    .cat.add_categories("Unknown")
    .fillna("Unknown")
)


# ==========================================
# 5. SALARY FEATURES
# ==========================================

df["has_salary"] = (
    df["salary_annual_usd"].notna()
)


# ==========================================
# 6. LOCATION FEATURES
# ==========================================

df["is_listed_major_metro"] = df["metro_region"].isin([
    "Bengaluru",
    "Delhi NCR",
    "Mumbai Metropolitan Region"
])


# ==========================================
# 7. WORK MODE FEATURES
# ==========================================

df["work_mode_category"] = (
    df["remote"]
    .fillna("Unknown")
    .str.strip()
    .str.lower()
    .replace({
        "remote": "Remote",
        "hybrid": "Hybrid",
        "onsite": "Onsite"
    })
)

df["work_mode_category"] = (
    df["work_mode_category"].where(
        df["work_mode_category"].isin(
            ["Remote", "Hybrid", "Onsite"]
        ),
        "Unknown"
    )
)


# ==========================================
# 8. COMPANY FEATURES
# ==========================================

df["company_name_length"] = (
    df["company"]
    .fillna("")
    .str.strip()
    .str.len()
)

df["company_name_word_count"] = (
    df["company"]
    .fillna("")
    .str.strip()
    .str.split()
    .str.len()
)

df["has_company_domain"] = (
    df["company_domain"]
    .fillna("")
    .str.strip()
    .ne("")
)


# ==========================================
# 9. VALIDATION
# ==========================================

print("\n========== FEATURE ENGINEERING CHECK ==========")

print("Final dataset shape:", df.shape)

new_columns = [
    "posted_year",
    "posted_month",
    "posted_month_name",
    "posted_quarter",
    "posted_day_name",
    "is_weekend",
    "skills_count",
    "has_skills",
    "skills_count_category",
    "has_experience_data",
    "experience_category",
    "has_salary",
    "is_listed_major_metro",
    "work_mode_category",
    "company_name_length",
    "company_name_word_count",
    "has_company_domain"
]

print("\nNew engineered columns:")
print(new_columns)

print("\nFeature preview:")
print(
    df[new_columns]
    .head(10)
    .to_string(index=False)
)

print("\n========== SKILLS ANALYSIS ==========")

print("\nSkills count statistics:")
print(df["skills_count"].describe())

print("\nSkills complexity distribution:")
print(df["skills_count_category"].value_counts())

print("\nSkills availability:")
print(df["has_skills"].value_counts())

print("\n========== EXPERIENCE ANALYSIS ==========")

print("\nExperience data availability:")
print(df["has_experience_data"].value_counts())

print("\nExperience category distribution:")
print(df["experience_category"].value_counts())

print("\n========== SALARY ANALYSIS ==========")

print("\nSalary availability:")
print(df["has_salary"].value_counts())

print("\n========== DATE ANALYSIS ==========")

print("\nWeekend posting analysis:")
print(df["is_weekend"].value_counts())

print("\n========== LOCATION ANALYSIS ==========")

print("\nMajor metro posting analysis:")
print(df["is_listed_major_metro"].value_counts())

print("\nMajor metro regions:")
print(
    df.loc[
        df["is_listed_major_metro"],
        "metro_region"
    ].value_counts()
)

print("\n========== WORK MODE ANALYSIS ==========")

print(df["work_mode_category"].value_counts())

print("\n========== COMPANY ANALYSIS ==========")

print("\nCompany name length:")
print(df["company_name_length"].describe())

print("\nCompany name word count:")
print(df["company_name_word_count"].describe())

print("\nCompany domain availability:")
print(df["has_company_domain"].value_counts())


# ==========================================
# 10. SAVE FEATURED DATASET
# ==========================================

df.to_csv(OUTPUT_PATH, index=False)

print("\nFeatured dataset saved successfully!")
print("Location:", OUTPUT_PATH)
