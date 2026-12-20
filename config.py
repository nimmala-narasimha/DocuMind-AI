
import os
from pathlib import Path
from dotenv import load_dotenv

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# Application settings
APP_NAME = "DocuMind AI"
APP_VERSION = "1.0.0"

# Directory settings
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"

# AI settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Document settings
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Retrieval settings
TOP_K = 4

# Create required directories
for directory in (
    UPLOAD_DIR,
    PROCESSED_DIR,
    VECTOR_STORE_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)
