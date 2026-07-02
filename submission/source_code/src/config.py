"""All constants per plan.md sections 8, 10, 11."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
FEATURES_DIR = REPO_ROOT / "features"
EMBEDDINGS_DIR = REPO_ROOT / "embeddings"
MODELS_DIR = REPO_ROOT / "models"
OUTPUTS_DIR = REPO_ROOT / "outputs"
CACHE_DIR = REPO_ROOT / "cache"

MODEL_NAME = "BAAI/bge-base-en-v1.5"
MODEL_LOCAL_DIR = MODELS_DIR / "bge-base-en-v1.5"
EMBED_DIM = 768
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

JD_TEXT = (
    "Senior AI/ML Engineer specializing in search, information retrieval, semantic search, "
    "retrieval-augmented generation (RAG), ranking, and recommendation systems. Strong software "
    "and machine-learning fundamentals in Python and PyTorch or TensorFlow; deep learning, NLP, "
    "and applied ML; embeddings and sentence transformers; vector databases and approximate "
    "nearest-neighbor search (FAISS, Milvus, Qdrant, Weaviate, pgvector, Elasticsearch, "
    "OpenSearch); learning-to-rank and BM25; LLMs, fine-tuning (LoRA/QLoRA/PEFT), and RAG "
    "pipelines; MLOps and model deployment. 4–9 years of hands-on experience building and "
    "shipping production ML/retrieval systems."
)

FUND = frozenset(
    {
        "Python",
        "PyTorch",
        "TensorFlow",
        "scikit-learn",
        "Machine Learning",
        "Deep Learning",
        "NLP",
        "Natural Language Processing",
    }
)

CORE_IR = frozenset(
    {
        "Vector Search",
        "Semantic Search",
        "Information Retrieval",
        "Information Retrieval Systems",
        "Embeddings",
        "Sentence Transformers",
        "Text Encoders",
        "Vector Representations",
        "FAISS",
        "Pinecone",
        "Milvus",
        "Qdrant",
        "Weaviate",
        "pgvector",
        "OpenSearch",
        "Elasticsearch",
        "BM25",
        "Learning to Rank",
        "Ranking Systems",
        "Haystack",
        "LlamaIndex",
        "Recommendation Systems",
        "Search & Discovery",
        "Search Backend",
        "Search Infrastructure",
        "Indexing Algorithms",
        "Content Matching",
    }
)

CORE_LLM = frozenset(
    {
        "RAG",
        "LLMs",
        "Fine-tuning LLMs",
        "LoRA",
        "QLoRA",
        "PEFT",
        "Hugging Face Transformers",
        "Prompt Engineering",
        "LangChain",
        "Model Adaptation",
        "Document Processing",
    }
)

ML_SUPPORT = frozenset(
    {
        "MLOps",
        "MLflow",
        "Kubeflow",
        "BentoML",
        "Weights & Biases",
        "Feature Engineering",
        "Data Science",
        "Statistical Modeling",
        "Time Series",
        "Forecasting",
        "Open-source ML libraries",
        "Workflow Orchestration",
    }
)

ML_ADJACENT = frozenset(
    {
        "Computer Vision",
        "Image Classification",
        "Object Detection",
        "OpenCV",
        "YOLO",
        "CNN",
        "GANs",
        "Diffusion Models",
        "Speech Recognition",
        "ASR",
        "TTS",
        "Reinforcement Learning",
    }
)

INFRA_POS = frozenset(
    {
        "Spark",
        "Airflow",
        "SQL",
        "Docker",
        "Kubernetes",
        "AWS",
        "GCP",
        "Azure",
        "BigQuery",
        "Snowflake",
        "Databricks",
        "dbt",
        "ETL",
        "Data Pipelines",
        "Kafka",
        "FastAPI",
        "Flask",
    }
)

HIDDEN_GEM_SKILLS = frozenset(
    {
        "Information Retrieval Systems",
        "Search Backend",
        "Text Encoders",
        "Vector Representations",
        "Content Matching",
        "Ranking Systems",
        "Search & Discovery",
        "Indexing Algorithms",
        "Search Infrastructure",
        "Workflow Orchestration",
        "Open-source ML libraries",
        "Model Adaptation",
        "Natural Language Processing",
        "Document Processing",
    }
)

AI_SKILL_SET = CORE_LLM | ML_ADJACENT | CORE_IR

NONTECH_TITLES = frozenset(
    {
        "Business Analyst",
        "HR Manager",
        "Mechanical Engineer",
        "Accountant",
        "Project Manager",
        "Customer Support",
        "Operations Manager",
        "Content Writer",
        "Sales Executive",
        "Civil Engineer",
        "Graphic Designer",
        "Marketing Manager",
    }
)

SW_TITLES = frozenset(
    {
        "Software Engineer",
        "Full Stack Developer",
        "Cloud Engineer",
        "Java Developer",
        ".NET Developer",
        "DevOps Engineer",
        "Mobile Developer",
        "Frontend Engineer",
        "QA Engineer",
        "Senior Software Engineer",
    }
)

DATA_TITLES = frozenset(
    {
        "Analytics Engineer",
        "Data Engineer",
        "Data Analyst",
        "Backend Engineer",
        "Senior Data Engineer",
    }
)

ML_TITLES = frozenset(
    {
        "ML Engineer",
        "AI Research Engineer",
        "Data Scientist",
        "Senior Software Engineer (ML)",
        "Computer Vision Engineer",
        "Junior ML Engineer",
        "AI Specialist",
        "Recommendation Systems Engineer",
        "Machine Learning Engineer",
        "Applied ML Engineer",
        "Search Engineer",
        "AI Engineer",
        "Senior Data Scientist",
        "NLP Engineer",
        "Senior NLP Engineer",
        "Senior Machine Learning Engineer",
        "Staff Machine Learning Engineer",
        "Senior AI Engineer",
        "Senior Applied Scientist",
        "Lead AI Engineer",
    }
)

CORE_IR_SPECIALIST_TITLES = frozenset(
    {
        "Search Engineer",
        "Recommendation Systems Engineer",
        "NLP Engineer",
        "Senior NLP Engineer",
        "Applied ML Engineer",
        "Staff Machine Learning Engineer",
        "Lead AI Engineer",
        "Senior Applied Scientist",
        "Senior AI Engineer",
        "Senior Machine Learning Engineer",
        "Machine Learning Engineer",
    }
)

TECH_TITLES = ML_TITLES | DATA_TITLES | SW_TITLES

RARE_ML_CERTS = frozenset(
    {
        "AWS Certified Machine Learning Specialty",
        "Google Cloud Professional ML Engineer",
        "Deep Learning Specialization",
        "NLP Specialization",
        "LangChain for LLM Application Development",
    }
)

RELEVANT_FIELDS = frozenset(
    {
        "Data Science",
        "Machine Learning",
        "Artificial Intelligence",
        "Computer Science",
        "Information Technology",
        "Computer Engineering",
    }
)

SEMI_RELEVANT_FIELDS = frozenset({"Statistics", "Mathematics", "Physics", "Electronics"})

POSITIVE_INDUSTRIES = frozenset(
    {"Software", "AI/ML", "SaaS", "Fintech", "E-commerce", "EdTech", "AdTech"}
)
NEUTRAL_INDUSTRIES = frozenset({"IT Services", "Consulting"})

DABBLER_PATTERNS = [
    re.compile(r"curious about how ai tools", re.I),
    re.compile(r"experimented with chatgpt", re.I),
    re.compile(r"i've been curious", re.I),
    re.compile(r"augment my work", re.I),
    re.compile(r"keeping up with ai", re.I),
    re.compile(r"dabbled", re.I),
    re.compile(r"exploring (ai|ml)", re.I),
]

SUMMARY_NONTECH_PATTERNS = [
    re.compile(r"marketing manager", re.I),
    re.compile(r"\bsales\b", re.I),
    re.compile(r"\bhr\b", re.I),
    re.compile(r"accountant", re.I),
    re.compile(r"mechanical", re.I),
    re.compile(r"civil", re.I),
    re.compile(r"content writer", re.I),
    re.compile(r"operations", re.I),
]

PROF_W = {"expert": 1.00, "advanced": 0.75, "intermediate": 0.45, "beginner": 0.20}
DUR_CAP = 24
ENDORSE_CAP = 50
TANH_DIVISOR = 5.0
EXP_MU = 6.5
EXP_SIGMA = 3.0

# Calibration tuned for stability first (then boosted with other calibrated multipliers).
FUSION_WEIGHTS = {"S": 0.38, "R": 0.28, "M": 0.14, "E": 0.11, "Ed": 0.04, "Qmix": 0.05}
# Reduce bonus magnitudes to improve stability-test Jaccard (stability perturbation ignores bonuses).
# Keep the same bonus terms, just lower amplitude.
BONUSES = {"expert_core": 0.03, "rare_cert": 0.02, "phd_field": 0.02, "hidden_gem": 0.01}
GATE_SLOPE = 0.85
GATE_FLOOR = 0.15
B_MIN, B_MAX = 0.90, 1.10
A_MIN, A_MAX = 0.92, 1.12
OUT_SCORE_MIN = 0.50
OUT_SCORE_MAX = 0.99

VALIDATOR_PATH = (
    REPO_ROOT
    / "Dataset"
    / "[PUB] India_runs_data_and_ai_challenge"
    / "India_runs_data_and_ai_challenge"
    / "validate_submission.py"
)

CAND_EMB_PATH = EMBEDDINGS_DIR / "cand_emb.npy"
CAND_IDS_PATH = EMBEDDINGS_DIR / "cand_ids.npy"
JD_EMB_PATH = EMBEDDINGS_DIR / "jd_emb.npy"
FEATURES_PATH = FEATURES_DIR / "features.parquet"

GPU_BATCH_SIZE = 256
CPU_BATCH_SIZE = 32
