import os
from pathlib import Path
from dotenv import load_dotenv


# Load .env file
load_dotenv()

# Assign env variables
AZURE_API_KEY = os.getenv("AZURE_API_KEY")

# Directory holding templates and candidate pathologies for each model and subspecialty
DATA_DIR = Path(__file__).resolve().parent / "data"
