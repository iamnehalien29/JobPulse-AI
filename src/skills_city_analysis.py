import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/india_jobs_featured.csv")

print("Dataset shape:", df.shape)

print(df[["city_clean", "skills"]].head(10))

python_jobs = df[
    df["skills"].fillna("").str.contains(
        "python",
        case=False,
        regex=False
    )
]
python_city_counts = (
    python_jobs
    .groupby("city_clean")
    .size()
    .sort_values(ascending=False)
    .head(15)
)

print("\n========== TOP 15 CITIES FOR PYTHON JOBS ==========")
print(python_city_counts)


# ==========================================
# DATA & AI JOB CLASSIFICATION
# ==========================================

# 1. Jobs explicitly classified as Data & AI
category_mask = (
    df["category"]
    .fillna("")
    .str.strip()
    .str.lower() == "data & ai"
)

# 2. Jobs classified under the data role
role_mask = (
    df["role"]
    .fillna("")
    .str.strip()
    .str.lower() == "data"
)

# 3. Jobs mentioning specific Data & AI skills
data_ai_skill_terms = [
    "machine learning",
    "deep learning",
    "artificial intelligence",
    "data analysis",
    "data modeling",
    "power bi"
]

target_skills = data_ai_skill_terms

skills_normalized = (
    df["skills"]
    .fillna("")
    .str.lower()
    .str.split("|")
)

skill_mask = skills_normalized.apply(
    lambda job_skills: any(
        skill.strip() in data_ai_skill_terms
        for skill in job_skills
    )
)

# Combine the three classification methods
df["has_data_ai_skills"] = (
    category_mask | role_mask | skill_mask
)

data_ai_jobs = df[df["has_data_ai_skills"]].copy()

# Display classification results
print("\n========== DATA & AI CLASSIFICATION ==========")

print("Category matches:", category_mask.sum())
print("Data role matches:", role_mask.sum())
print("Relevant skill matches:", skill_mask.sum())

print(
    "Total unique Data & AI jobs:",
    len(data_ai_jobs)
)

print("\n========== DATA & AI JOBS BY CITY ==========")

print(
    data_ai_jobs["city_clean"]
    .value_counts()
    .head(15)
)
# ==========================================
# CITY-WISE DATA & AI SKILL DEMAND
# ==========================================

city_skill_data = {}

for skill in target_skills:

    skill_mask = df["skills"].fillna("").apply(
        lambda x: skill in [
            s.strip().lower() for s in x.split("|")
        ]
    )

    skill_jobs = df[skill_mask]

    city_skill_data[skill] = (
        skill_jobs.groupby("city_clean").size()
    )

comparison_df = pd.DataFrame(city_skill_data).fillna(0)

comparison_df["total_skill_postings"] = (
    comparison_df.sum(axis=1)
)

comparison_df = comparison_df.sort_values(
    "total_skill_postings",
    ascending=False
)

print("\n========== CITY-WISE DATA & AI SKILL DEMAND ==========")
print(comparison_df.head(15))

# ==========================================
# DATA & AI SKILL DEMAND HEATMAP
# ==========================================

import seaborn as sns

heatmap_data = comparison_df.drop(
    columns="total_skill_postings"
).head(15)

plt.figure(figsize=(12, 8))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".0f",
    cmap="YlGnBu"
)

plt.title("Data & AI Skill Demand by City")
plt.xlabel("Skills")
plt.ylabel("Cities")

plt.tight_layout()

plt.savefig(
    "reports/city_skill_demand_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================
# TOP 15 CITIES BY DATA & AI JOB POSTINGS
# ==========================================

city_data_ai_counts = (
    data_ai_jobs["city_clean"]
    .dropna()
    .value_counts()
    .head(15)
    .sort_values(ascending=True)
)

plt.figure(figsize=(12, 8))

bars = plt.barh(
    city_data_ai_counts.index,
    city_data_ai_counts.values
)

# Add posting counts
for bar in bars:
    width = bar.get_width()

    plt.text(
        width + 5,
        bar.get_y() + bar.get_height() / 2,
        f"{int(width):,}",
        va="center",
        fontsize=9
    )

plt.title(
    "Top 15 Indian Cities by Data & AI Job Postings",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Number of Job Postings")
plt.ylabel("City")

plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()

output_path = "reports/figures/top_15_data_ai_cities.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"City chart saved successfully: {output_path}")
