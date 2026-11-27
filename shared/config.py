import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

def load_neo4j_config(filepath=None):
    path = Path(filepath) if filepath else PROJECT_ROOT / "config.txt"
    cfg = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    cfg[k.strip()] = v.strip()
    return {
        "URI": os.getenv("NEO4J_URI", cfg.get("URI")),
        "USERNAME": os.getenv("NEO4J_USERNAME", cfg.get("USERNAME")),
        "PASSWORD": os.getenv("NEO4J_PASSWORD", cfg.get("PASSWORD")),
    }

# LLM provider keys (set in local .env, never committed)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
HF_API_KEY = os.getenv("HF_API_KEY")