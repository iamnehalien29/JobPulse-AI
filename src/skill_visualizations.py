
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load skill demand data
df = pd.read_csv("data/processed/skill_demand.csv")
df["demand_percentage"] = (
    df["unique_job_postings"] / 19994
) * 100

# Select top 20 skills
top_skills = df.sort_values(
    by="unique_job_postings",
    ascending=False
).head(20)

# Reverse order for horizontal bar chart
top_skills = top_skills.sort_values(
    by="unique_job_postings",
    ascending=True
)

# Create chart
plt.figure(figsize=(12, 8))

bars = plt.barh(
    top_skills["skill"],
    top_skills["unique_job_postings"]
)

# Add labels to bars
for bar, percentage in zip(bars, top_skills["demand_percentage"]):
    width = bar.get_width()

    plt.text(
        width + 15,
        bar.get_y() + bar.get_height() / 2,
        f"{int(width):,} ({percentage:.2f}%)",
        va="center",
        fontsize=9
    )

# Chart formatting
plt.title(
    "Top 20 Most In-Demand Skills in India's Tech Job Market",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Number of Job Postings")
plt.ylabel("Skills")

plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()

# Save chart
output_path = Path("reports/figures/top_20_skill_demand.png")
plt.savefig(output_path, dpi=300, bbox_inches="tight")

plt.show()

print(f"Chart saved successfully: {output_path}")

# ==========================================
# SKILL CATEGORY DISTRIBUTION
# ==========================================

# Load category distribution data
category_df = pd.read_csv(
    "data/processed/skill_category_distribution.csv"
)

# Calculate percentage of total skill mentions
total_mentions = category_df["skill_mentions"].sum()

category_df["percentage"] = (
    category_df["skill_mentions"] / total_mentions
) * 100

# Sort categories for horizontal bar chart
category_df = category_df.sort_values(
    by="skill_mentions",
    ascending=True
)

# Create chart
plt.figure(figsize=(12, 7))

bars = plt.barh(
    category_df["category"],
    category_df["skill_mentions"]
)

# Add count and percentage labels
for bar, percentage in zip(
    bars,
    category_df["percentage"]
):
    width = bar.get_width()

    plt.text(
        width + 1000,
        bar.get_y() + bar.get_height() / 2,
        f"{int(width):,} ({percentage:.2f}%)",
        va="center",
        fontsize=9
    )

# Formatting
plt.title(
    "Distribution of Skill Mentions by Category",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Number of Skill Mentions")
plt.ylabel("Skill Category")

plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()

# Save chart
output_path = Path(
    "reports/figures/skill_category_distribution.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"Category chart saved successfully: {output_path}")

# ==========================================
# TOP 15 DATA & AI SKILLS
# ==========================================

data_ai_df = pd.read_csv(
    "data/processed/data_ai_skill_demand.csv"
)

# Select top 15 skills
data_ai_top = data_ai_df.sort_values(
    by="unique_job_postings",
    ascending=False
).head(15)

# Reverse order for horizontal chart
data_ai_top = data_ai_top.sort_values(
    by="unique_job_postings",
    ascending=True
)

plt.figure(figsize=(12, 8))

bars = plt.barh(
    data_ai_top["skill"],
    data_ai_top["unique_job_postings"]
)

# Add labels
for bar, percentage in zip(
    bars,
    data_ai_top["demand_percentage"]
):
    width = bar.get_width()

    plt.text(
        width + 15,
        bar.get_y() + bar.get_height() / 2,
        f"{int(width):,} ({percentage:.2f}%)",
        va="center",
        fontsize=9
    )

plt.title(
    "Top 15 Data & AI Skills in India's Job Market",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Number of Job Postings")
plt.ylabel("Data & AI Skills")

plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()

output_path = Path(
    "reports/figures/top_15_data_ai_skills.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"Data & AI chart saved successfully: {output_path}")
