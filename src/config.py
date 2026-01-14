from pathlib import Path
import os

from dotenv import load_dotenv
from groq import Groq

# Base project dir: email_to_qa_dataset/
BASE_DIR = Path(__file__).resolve().parents[1]

# Load environment variables from .env
load_dotenv(BASE_DIR / ".env")

# Groq API settings
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")

GROQ_MODEL = "llama-3.3-70b-versatile"
groq_client = Groq(api_key=GROQ_API_KEY)

# Data paths
EMAILS_FILE = BASE_DIR / "data" / "messages.xlsx"
OUTPUT_QA_FILE = BASE_DIR / "data" / "Chatbot_Dataset_from_emails.xlsx"

