from google import genai
from langchain_google_genai import GoogleGenerativeAIEmbeddings
# from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
import os
from pathlib import Path
from dotenv import load_dotenv

MODEL_NAME = 'models/gemini-embedding-001'

ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=ROOT_ENV, override=True)

API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError(f"Falta GOOGLE_API_KEY o GEMINI_API_KEY en {ROOT_ENV}")

embeddings_google_genai = genai.Client(api_key=API_KEY)

embeddings_model_langchain = GoogleGenerativeAIEmbeddings(model=MODEL_NAME)

# embeddings_model_llama_index = GoogleGenAIEmbedding(model_name=MODEL_NAME, embed_batch_size=1)