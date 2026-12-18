import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    DISCORD_TOKEN = os.getenv("DISCORD_TOKEN", "").strip()
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite").strip()

    GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "7"))
    INDIVIDUAL_MIN_DELAY = 3.0
    INDIVIDUAL_MAX_DELAY = 5.0
    GROUP_MIN_DELAY = 5.0
    GROUP_MAX_DELAY = 15.0
    GROUP_CONTEXT_MESSAGES = 12
    MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "1200"))
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.8"))

    BOT_NAME = os.getenv("BOT_NAME", "Bloomy AI").strip()
    DATABASE_PATH = os.getenv("DATABASE_PATH", "data/bloomy.db")

    DEFAULT_LANGUAGE = "Arabic"
    DEFAULT_DIALECT = "Saudi"
    DEFAULT_PERSONALITY = "Friendly"
    DEFAULT_MEMORY_MODE = "normal"

    # The stored history can be large, but only this much text is sent to Gemini.
    MAX_HISTORY_CHARS = int(os.getenv("MAX_HISTORY_CHARS", "24000"))
    MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "100"))
    MAX_CONCURRENT_AI_REQUESTS = int(os.getenv("MAX_CONCURRENT_AI_REQUESTS", "2"))
    IMAGE_MODEL = os.getenv("IMAGE_MODEL", "imagen-4.0-generate-001").strip()
    IMAGE_TIMEOUT_SECONDS = int(os.getenv("IMAGE_TIMEOUT_SECONDS", "75"))
    MAX_IMAGE_BYTES = 8 * 1024 * 1024
    DISCORD_MESSAGE_LIMIT = 1900

    MEMORY_LIMITS = {
        "short": 10,
        "normal": 50,
        "long": 200,
        "professional": 500,
        "complex": 500,
    }

    @classmethod
    def validate(cls):
        missing = []
        if not cls.DISCORD_TOKEN:
            missing.append("DISCORD_TOKEN")
        if not cls.GEMINI_API_KEY:
            missing.append("GEMINI_API_KEY")
        if missing:
            raise RuntimeError("Missing environment variables: " + ", ".join(missing))
        if not cls.GEMINI_MODEL:
            raise RuntimeError("GEMINI_MODEL cannot be empty.")
        if cls.GEMINI_TIMEOUT_SECONDS < 1:
            raise RuntimeError("GEMINI_TIMEOUT_SECONDS must be positive.")
        if cls.MAX_OUTPUT_TOKENS < 1:
            raise RuntimeError("MAX_OUTPUT_TOKENS must be positive.")
        if not 0 <= cls.TEMPERATURE <= 2:
            raise RuntimeError("TEMPERATURE must be between 0 and 2.")
        if cls.MAX_HISTORY_CHARS < 1000:
            raise RuntimeError("MAX_HISTORY_CHARS must be at least 1000.")
        Path(cls.DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)
        return True
