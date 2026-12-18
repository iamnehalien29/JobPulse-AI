import pandas as pd

df = pd.read_csv("data/processed/india_jobs_featured.csv")

print("Dataset shape:", df.shape)

print("\n========== EXPERIENCE COLUMN ==========")

print(df["seniority"].value_counts(dropna=False))

# ==========================================
# TOP SKILLS IN DATA & AI JOBS
# ==========================================

data_ai_skills = [
    "python",
    "sql",
    "data analysis",
    "machine learning",
    "power bi",
    "tableau",
    "deep learning",
    "data science",
    "data engineering",
    "pandas",
    "numpy",
    "aws"
]

# Identify Data & AI job postings
data_ai_jobs = df[
    df["skills"].fillna("").apply(
        lambda x: any(
            skill in [
                s.strip().lower()
                for s in x.split("|")
            ]
            for skill in data_ai_skills
        )
    )
].copy()

print("\n========== DATA & AI JOB ANALYSIS ==========")

print("Total Data & AI jobs:", len(data_ai_jobs))

# Extract all skills from these jobs
all_skills = (
    data_ai_jobs["skills"]
    .dropna()
    .str.split("|")
    .explode()
    .str.strip()
    .str.lower()
)

# Remove empty values
all_skills = all_skills[all_skills != ""]

# Count skills
top_skills = all_skills.value_counts()

print("\n========== TOP 20 DATA & AI SKILLS ==========")

print(top_skills.head(20))

# ==========================================
# SKILL DEMAND BY EXPERIENCE LEVEL
# ==========================================

skills_to_analyze = [
    "python",
    "sql",
    "machine learning",
    "power bi",
    "aws",
    "excel",
    "tableau"
]

# ==========================================
# SKILL DEMAND BY EXPERIENCE
# ==========================================

import matplotlib.pyplot as plt
import seaborn as sns

print("\n========== SKILL DEMAND BY EXPERIENCE ==========")

# Standardize missing experience values
data_ai_jobs["seniority"] = (
    data_ai_jobs["seniority"].fillna("not specified").str.lower()
)

# Calculate total jobs in each experience category
experience_order = [
    "intern",
    "entry",
    "senior",
    "manager",
    "lead",
    "director",
    "executive",
    "not specified"
]

experience_totals = (
    data_ai_jobs["seniority"].value_counts()
)

# Initialize skill demand matrix
skill_demand = pd.DataFrame(
    index=skills_to_analyze,
    columns=experience_order,
    dtype=float
)

# Calculate exact skill demand percentages
for skill in skills_to_analyze:

    skill_mask = data_ai_jobs["skills"].fillna("").apply(
        lambda x: skill in [
            s.strip().lower() for s in x.split("|")
        ]
    )

    skill_counts = (
        data_ai_jobs[skill_mask]
        .groupby("seniority")
        .size()
    )

    for experience in experience_order:

        total_jobs = experience_totals.get(experience, 0)

        jobs_with_skill = skill_counts.get(experience, 0)

        if total_jobs > 0:
            skill_demand.loc[skill, experience] = (
                jobs_with_skill / total_jobs
            ) * 100

# Display results
print("\n========== SKILL DEMAND MATRIX ==========")
print(skill_demand.round(2).fillna(0))

# ==========================================
# SKILL DEMAND HEATMAP
# ==========================================

plt.figure(figsize=(12, 7))

sns.heatmap(
    skill_demand.astype(float),
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    linewidths=0.5,
    cbar_kws={"label": "Job Demand (%)"}
)

plt.title(
    "Data & AI Skill Demand Across Experience Levels",
    fontsize=15,
    pad=15
)

plt.xlabel("Experience Level")
plt.ylabel("Technical Skills")

plt.tight_layout()

plt.savefig(
    "data/processed/experience_skill_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
