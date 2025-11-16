from langchain_google_genai import ChatGoogleGenerativeAI
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("Falta GOOGLE_API_KEY o GEMINI_API_KEY en el .env")

llm_langchain = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    google_api_key=API_KEY,
    temperature=0.3
)

llm_google_genai = genai.Client(api_key=API_KEY)