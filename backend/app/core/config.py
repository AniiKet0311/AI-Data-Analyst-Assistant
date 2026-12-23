import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BACKEND_DIR / ".env")


class Settings:
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
    OPENAI_MODEL: str = os.getenv(
        "OPENAI_MODEL",
        "gpt-6.3-astra",
    ).strip()
    OPENAI_ENABLED: bool = (
        os.getenv("OPENAI_ENABLED", "true").lower() == "true"
    )


settings = Settings()