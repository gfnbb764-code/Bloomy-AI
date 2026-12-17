import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

class Config:
    DISCORD_TOKEN = os.getenv("DISCORD_TOKEN", "").strip()
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    BOT_NAME = os.getenv("BOT_NAME", "Bloomy AI").strip()
    DATABASE_PATH = os.getenv("DATABASE_PATH", "data/bloomy.db")
    MEMORY_LIMITS = {"short": 10, "normal": 50, "long": 200, "complex": 500}
    DEFAULT_LANGUAGE = "Arabic"
    DEFAULT_DIALECT = "Saudi"
    DEFAULT_PERSONALITY = "Friendly"
    MAX_OUTPUT_TOKENS = 1200
    TEMPERATURE = 0.8
    DISCORD_MESSAGE_LIMIT = 1900
    GEMINI_TIMEOUT_SECONDS = 45

    @classmethod
    def validate(cls):
        missing = [k for k, v in {
            "DISCORD_TOKEN": cls.DISCORD_TOKEN,
            "GEMINI_API_KEY": cls.GEMINI_API_KEY
        }.items() if not v]
        if missing:
            raise RuntimeError("Missing environment variables: " + ", ".join(missing))

Path(Config.DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)
