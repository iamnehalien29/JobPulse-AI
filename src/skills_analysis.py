
import pandas as pd

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/processed/india_jobs_featured.csv")

df = df.reset_index(drop=True)
df["job_id"] = df.index

print("Dataset shape:", df.shape)
print("Total job postings:", len(df))


# ==========================================
# 2. EXPLODE AND CLEAN SKILLS
# ==========================================

skill_data = df[["job_id", "skills"]].dropna().copy()

skill_data["skill"] = skill_data["skills"].str.split("|")
skill_data = skill_data.explode("skill")

skill_data["skill"] = (
    skill_data["skill"]
    .str.strip()
    .str.lower()
)

skill_data = skill_data[skill_data["skill"].ne("")].copy()


# ==========================================
# 3. NORMALIZE SKILL NAMES
# ==========================================

skill_aliases = {
    "communication skills": "communication",
    "powerbi": "power bi",
    "js": "javascript",
    "nodejs": "node.js",
    "reactjs": "react",
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "react.js": "react",
    "ms excel": "excel",
    "problemsolving": "problem solving", "negotiation skills": "negotiation",
"microsoft excel": "excel",
"microsoft office": "ms office",
"rest api": "rest apis",
"restful apis": "rest apis",
"cicd": "ci/cd",
"problemsolving skills": "problem solving",
"google cloud platform": "gcp",
"llms": "llm"
}

skill_data["skill"] = skill_data["skill"].replace(skill_aliases)

skill_data = skill_data.drop_duplicates(
    subset=["job_id", "skill"]
)


# ==========================================
# 4. TOP SKILLS BY JOB POSTINGS
# ==========================================

skill_demand = (
    skill_data.groupby("skill")["job_id"]
    .nunique()
    .sort_values(ascending=False)
)

skill_percentage = skill_demand / len(df) * 100

top_skills = pd.DataFrame({
    "unique_job_postings": skill_demand,
    "demand_percentage": skill_percentage.round(2)
})

print("\n========== TOP 25 SKILLS ==========")
print(top_skills.head(25).to_string())


# ==========================================
# 5. SKILL CATEGORY CLASSIFICATION
# ==========================================

skill_categories = {
    "Programming": [
        "python", "java", "javascript", "typescript",
        "c", "c++", "c#", "php", "ruby", "go", "rust",
        "html", "css", "react", "angular", "node.js",
        "spring boot", ".net", "html5", "full stack", "selenium","r", "json", "xml",
        "fastapi", "system design","css3", "testing", "api", "django",
"backend architecture", "quality assurance",
"solution design", "golang", "angularjs",
"rest", "restful api","soap", "redux", "scripting", "data structures",
"performance tuning", "debugging", ".net core"
    ],

    "Cloud & DevOps": [
        "aws", "azure", "gcp", "docker", "kubernetes",
        "terraform", "jenkins", "linux", "ci/cd",
        "devops", "kafka", "automation", "cloud", "azure devops", "ansible", "cicd",
"grafana", "distributed systems","powershell","prometheus", "security", "bash",
"github actions","google cloud platform", "cloud platforms",
"incident management", "active directory",
"splunk", "itil"
    ],

    "Data & AI": [
        "sql", "data analysis", "data analytics",
        "analytics", "machine learning",
        "artificial intelligence", "generative ai",
        "power bi", "pandas", "numpy", "tensorflow",
        "pytorch", "scikit-learn", "deep learning",
        "data modeling", "data visualization",
        "financial analysis", "excel","cloud", "azure devops", "ansible", "cicd",
"grafana", "distributed systems", "tableau", "reporting", "forecasting",
"etl", "data management", "data science",
"data engineering", "snowflake","pyspark", "nlp", "llm", "databricks",
"langchain", "data governance", "google analytics","ai tools","spark", "prompt engineering", "rag",
"data warehousing", "mlops", "agentic ai","llms", "data quality"
    ],

    "Databases": [
        "mysql", "postgresql", "mongodb", "redis",
        "oracle", "sqlite", "sql server","nosql"
    ],

    "Business & Soft Skills": [
        "communication", "negotiation",
        "project management", "stakeholder management",
        "business development", "sales",
        "analytical skills", "problem solving",
        "interpersonal skills", "leadership",
        "customer service", "troubleshooting", "agile", "documentation", "presentation skills",
        "team management", "networking","organizational skills", "product management","attention to detail",
        "budgeting","relationship management", "scrum",
"sales strategy", "change management",
"process improvement", "account management",
"team leadership", "relationship building",
"time management", "collaboration",
"agile methodologies",
    "inventory management","written communication", "technical support",
"recruitment", "procurement",
"customer support", "training",
"market analysis", "market intelligence",
"client relationship management","effective communication", "verbal communication",
"operations", "program management",
"hr operations", "talent acquisition",
"sales head", "performance management",
"research"
    ],

    "Tools & Productivity": [
        "git", "github", "jira", "visual studio code",
        "figma", "ms office", "powerpoint",
        "autocad", "sap", "salesforce",
        "rest apis", "apis", "microservices",
        "microservices architecture","crm", "crm tools", "restful apis",
"rest api", "microsoft office", "microsoft excel",
"servicenow", "saas", "photoshop","google sheets", "confluence", "canva",
"erp", "erp systems", "word","microsoft office suite", "video editing",
"adobe creative suite", "illustrator",
"adobe photoshop", "customer relationship management","postman", "revit", "hubspot",
"adobe premiere pro"
    ],

    "Marketing & Sales": [
        "lead generation", "digital marketing",
        "marketing", "market research", "b2b sales", "seo","content creation", "social media marketing",
"google ads","social media", "performance marketing",
"email marketing", "it sales",
"campaign management", "social media management"
    ],

    "Finance & Risk": [
        "compliance", "risk management",
        "financial reporting", "accounting",
        "vendor management","financial modeling","regulatory compliance", "financial planning","finance","gst",
        "banking"
    ]
}


# ==========================================
# 6. ASSIGN CATEGORY TO EACH SKILL
# ==========================================

skill_to_category = {
    skill: category
    for category, skills in skill_categories.items()
    for skill in skills
}

skill_data["category"] = (
    skill_data["skill"]
    .map(skill_to_category)
    .fillna("Other / Unclassified")
)

print("\nSkill categories assigned successfully.")


# ==========================================
# DATA & AI SKILL DEMAND
# ==========================================

data_ai_skills = skill_data[
    skill_data["category"] == "Data & AI"
].copy()

data_ai_demand = (
    data_ai_skills.groupby("skill")["job_id"]
    .nunique()
    .sort_values(ascending=False)
)

data_ai_percentage = (
    data_ai_demand / len(df) * 100
)

data_ai_skill_summary = pd.DataFrame({
    "unique_job_postings": data_ai_demand,
    "demand_percentage": data_ai_percentage.round(2)
})

print("\n========== TOP 20 DATA & AI SKILLS ==========")
print(data_ai_skill_summary.head(20).to_string())



# ==========================================
# 7. UNIQUE JOB POSTINGS BY CATEGORY
# ==========================================

category_job_counts = (
    skill_data.groupby("category")["job_id"]
    .nunique()
    .sort_values(ascending=False)
)

print("\n========== JOB POSTINGS BY SKILL CATEGORY ==========")

for category, count in category_job_counts.items():
    percentage = count / len(df) * 100

    print(f"{category}: {count:,} jobs ({percentage:.2f}%)")


# ==========================================
# 8. SKILL MENTION DISTRIBUTION
# ==========================================

category_skill_counts = skill_data["category"].value_counts()

total_skill_mentions = len(skill_data)

category_percentages = (
    category_skill_counts / total_skill_mentions * 100
)

print("\n========== SKILL CATEGORY DISTRIBUTION ==========")

for category, count in category_skill_counts.items():
    percentage = category_percentages[category]

    print(f"{category}: {count:,} skill records ({percentage:.2f}%)")


# ==========================================
# 9. UNCLASSIFIED SKILLS
# ==========================================

unclassified = skill_data[
    skill_data["category"] == "Other / Unclassified"
]

unclassified_counts = (
    unclassified.groupby("skill")["job_id"]
    .nunique()
    .sort_values(ascending=False)
)

print("\n========== TOP 40 UNCLASSIFIED SKILLS ==========")
print(unclassified_counts.head(40).to_string())

print("\nTotal unique unclassified skills:", unclassified["skill"].nunique())
print("Total unclassified skill records:", len(unclassified))


# ==========================================
# 10. SAVE ANALYSIS OUTPUTS
# ==========================================

skill_demand.to_csv(
    "data/processed/skill_demand.csv",
    header=["unique_job_postings"]
)

category_job_counts.to_csv(
    "data/processed/skill_category_demand.csv",
    header=["unique_job_postings"]
)

category_skill_counts.to_csv(
    "data/processed/skill_category_distribution.csv",
    header=["skill_mentions"]
)
data_ai_skill_summary.to_csv(
    "data/processed/data_ai_skill_demand.csv"
)

print("\nAnalysis files saved successfully.")
print("\n========== SKILL ANALYSIS COMPLETE ==========")
