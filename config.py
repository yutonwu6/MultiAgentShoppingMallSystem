import os
from dotenv import load_dotenv

load_dotenv()

# Dashscope
TONGYI_MODEL = os.getenv("TONGYI_MODEL", "qwen-plus")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")

# LangSmith
LANGCHAIN_API_KEY = os.environ.get("LANGCHAIN_API_KEY")
LANGCHAIN_TRACING_V2 = os.environ.get("LANGCHAIN_TRACING_V2", "false").lower() == "true"
LANGCHAIN_ENDPOINT = os.environ.get("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
LANGCHAIN_PROJECT = os.environ.get("LANGCHAIN_PROJECT", "MultiAgentShoppingMallSystem")

# Database
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "postgres")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")

# Data
KAGGLE_DATASET = "shivamb/fashion-clothing-products-catalog"
PRODUCT_SAMPLE_SIZE = 100  # number of products to load