from qdrant_client import QdrantClient, AsyncQdrantClient
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os 

# the :memory: param indicates that the values are going to be stored in RAM because for this dema ou dataset is not that large.
# client = QdrantClient(":memory:")

load_dotenv()

client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
async_client = AsyncQdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))