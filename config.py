import os
from dotenv import load_dotenv

load_dotenv()

# LangChain + OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Chunking Configuration - Further reduced to minimize API usage during quota issues
CHUNK_SIZE = 400  # tokens per chunk (reduced for lower API usage)
CHUNK_OVERLAP = 50   # token overlap between chunks (reduced for lower API usage)

# Embedding Configuration - Using smaller model for cost efficiency
EMBEDDING_MODEL = "text-embedding-3-small"  # Changed from text-embedding-3-large
EMBEDDING_DIMENSION = 1536  # Smaller dimension = lower cost

# Extraction Configuration
EXTRACTION_MODEL = "gpt-4"
MAX_RETRIES = 1  # Reduced retries to minimize API usage during quota issues
CONFIDENCE_THRESHOLD = 0.5  # Lower threshold to accept results faster (fewer API calls)
MAX_CONTEXT_TOKENS = 3000  # Reduced context to use fewer tokens per call

# Parallel Processing Configuration
PARALLEL_EXTRACTION = True  # Enable parallel field extraction
MAX_WORKERS = 5  # Number of parallel workers (adjust based on your system and API limits)
