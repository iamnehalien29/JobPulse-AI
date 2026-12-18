print("RUNNING SALARY ANALYSIS FILE - VERSION 2")
import pandas as pd

df = pd.read_csv("data/processed/india_jobs_featured.csv")

print("Dataset shape:", df.shape)

print("\n========== SALARY COLUMNS ==========")

salary_columns = [
    col for col in df.columns
    if "salary" in col.lower() or "pay" in col.lower()
]

print("Salary columns found:", salary_columns)

print("\n========== SALARY DATA ==========")

for col in salary_columns:
    print(f"\nColumn: {col}")
    print(df[col].head(10))
    print(df[col].describe())

# ==========================================
# SALARY DISTRIBUTION ANALYSIS
# ==========================================

salary_df = df[df["salary_annual_usd"].notna()].copy()

print("\n========== SALARY DISTRIBUTION ==========")

print("Total salary records:", len(salary_df))

print("\nSalary percentiles:")

print(
    salary_df["salary_annual_usd"].quantile(
        [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )
)

print("\nSalary above $100,000:")

print(
    salary_df[
        salary_df["salary_annual_usd"] > 100000
    ][["salary_annual_usd"]].sort_values(
        "salary_annual_usd",
        ascending=False
    ).head(20)
)

print("\nSalary below $3,000:")

print(
    salary_df[
        salary_df["salary_annual_usd"] < 3000
    ][["salary_annual_usd"]].head(20)
)

# ==========================================
# INVESTIGATE SALARY OUTLIERS
# ==========================================

print("\n========== HIGH SALARY JOBS ==========")

high_salary = salary_df[
    salary_df["salary_annual_usd"] > 100000
]

columns_to_show = [
    "title",
    "company",
    "city_clean",
    "seniority",
    "salary_annual_usd"
]

available_columns = [
    col for col in columns_to_show
    if col in df.columns
]

print(
    high_salary[available_columns]
    .sort_values("salary_annual_usd", ascending=False)
    .to_string(index=False)
)

print("\n========== LOW SALARY JOBS ==========")

low_salary = salary_df[
    salary_df["salary_annual_usd"] < 3000
]

print(
    low_salary[available_columns]
    .sort_values("salary_annual_usd")
    .head(20)
    .to_string(index=False)
)
print("\n========== ALL SALARY-RELATED COLUMNS ==========")

for col in df.columns:
    if any(word in col.lower() for word in [
        "salary", "pay", "currency", "compensation"
    ]):
        print(f"\n{col}")
        print(df[col].dropna().head(10).to_list())

# ==========================================
# SALARY DATA COVERAGE
# ==========================================

total_jobs = len(df)
jobs_with_salary = df["salary_annual_usd"].notna().sum()
jobs_without_salary = df["salary_annual_usd"].isna().sum()

print("\n========== SALARY DATA COVERAGE ==========")

print("Total jobs:", total_jobs)
print("Jobs with salary:", jobs_with_salary)
print("Jobs without salary:", jobs_without_salary)

print(
    "Salary coverage:",
    round((jobs_with_salary / total_jobs) * 100, 2),
    "%"
)

print(
    "Missing salary:",
    round((jobs_without_salary / total_jobs) * 100, 2),
    "%"
)

import matplotlib.pyplot as plt

# Keep only available salary records
salary_df = df[df["salary_annual_usd"].notna()].copy()

# Histogram
plt.figure(figsize=(10, 5))

plt.hist(
    salary_df["salary_annual_usd"],
    bins=30,
    edgecolor="black"
)

plt.title("Annual Salary Distribution")
plt.xlabel("Annual Salary (USD)")
plt.ylabel("Number of Jobs")

plt.tight_layout()
plt.show(block=False)


# Box plot
plt.figure(figsize=(10, 3))

plt.boxplot(
    salary_df["salary_annual_usd"],
    orientation="horizontal"
)

plt.title("Annual Salary Box Plot")
plt.xlabel("Annual Salary (USD)")

plt.show(block=False)

plt.close("all")

# ==========================================
# SALARY STATISTICS
# ==========================================

salary_df = df[df["salary_annual_usd"].notna()].copy()

print("\n========== SALARY STATISTICS ==========")

print("Mean:", salary_df["salary_annual_usd"].mean())
print("Median:", salary_df["salary_annual_usd"].median())
print("Mode:", salary_df["salary_annual_usd"].mode().iloc[0])
print("Skewness:", salary_df["salary_annual_usd"].skew())

print("TEST: I REACHED THE END OF THE FILE")

# ==========================================
# SALARY BY EXPERIENCE LEVEL
# ==========================================

print("\n========== SALARY BY EXPERIENCE LEVEL ==========")

experience_salary = (
    salary_df
    .groupby("seniority")["salary_annual_usd"]
    .agg(["count", "mean", "median"])
    .sort_values("median", ascending=False)
)

print(experience_salary)

print("\n========== ORIGINAL SALARY COLUMNS ==========")

files = [
    "data/processed/india_jobs_featured.csv",
    "data/raw/job_postings_2026_sample.csv",
    "data/raw/indian_tech_career_intelligence_2026.csv"
]

for file in files:
    temp_df = pd.read_csv(file, nrows=5)

    print("\nFILE:", file)

    print([
        col for col in temp_df.columns
        if any(word in col.lower() for word in [
            "salary", "pay", "currency",
            "compensation", "rate", "wage"
        ])
    ])

print("\n========== ORIGINAL RAW SALARY RECORDS ==========")

raw_df = pd.read_csv(
    "data/raw/indian_tech_career_intelligence_2026.csv"
)

salary_columns = [
    "title",
    "company",
    "salary_minimum",
    "salary_maximum",
    "salary_currency"
]

available_columns = [
    col for col in salary_columns
    if col in raw_df.columns
]

salary_records = raw_df[
    raw_df["salary_minimum"].notna()
    | raw_df["salary_maximum"].notna()
]

print("Records with salary:", len(salary_records))

print(
    salary_records[available_columns]
    .head(20)
    .to_string(index=False)
)

print("\nCurrency distribution:")

print(
    salary_records["salary_currency"]
    .value_counts(dropna=False)
)