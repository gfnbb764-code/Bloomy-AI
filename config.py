import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    DISCORD_TOKEN = os.getenv("DISCORD_TOKEN", "").strip()
    HF_TOKEN = os.getenv("HF_TOKEN", "").strip()

    HF_MODEL = os.getenv("HF_MODEL", "openai/gpt-oss-120b:fastest").strip()
    HF_TIMEOUT_SECONDS = int(os.getenv("HF_TIMEOUT_SECONDS", "90"))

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

    MAX_HISTORY_CHARS = int(os.getenv("MAX_HISTORY_CHARS", "24000"))
    MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "220"))
    MAX_CONCURRENT_AI_REQUESTS = int(os.getenv("MAX_CONCURRENT_AI_REQUESTS", "2"))
    MAX_QUEUED_PER_CHANNEL = int(os.getenv("MAX_QUEUED_PER_CHANNEL", "6"))
    MAX_IMAGE_BYTES = 8 * 1024 * 1024
    DISCORD_MESSAGE_LIMIT = 1900

    MEMORY_LIMITS = {
        "short": 30,
        "normal": 80,
        "long": 150,
        "extra_long": 220,
        "professional": 220,
        "complex": 220,
    }

    @classmethod
    def validate(cls):
        missing = []
        if not cls.DISCORD_TOKEN:
            missing.append("DISCORD_TOKEN")
        if not cls.HF_TOKEN:
            missing.append("HF_TOKEN")
        if missing:
            raise RuntimeError("Missing environment variables: " + ", ".join(missing))
        if not cls.HF_MODEL:
            raise RuntimeError("HF_MODEL cannot be empty.")
        if cls.HF_TIMEOUT_SECONDS < 1:
            raise RuntimeError("HF_TIMEOUT_SECONDS must be positive.")
        if cls.MAX_OUTPUT_TOKENS < 1:
            raise RuntimeError("MAX_OUTPUT_TOKENS must be positive.")
        if cls.MAX_CONCURRENT_AI_REQUESTS < 1:
            raise RuntimeError("MAX_CONCURRENT_AI_REQUESTS must be positive.")
        if cls.MAX_QUEUED_PER_CHANNEL < 1:
            raise RuntimeError("MAX_QUEUED_PER_CHANNEL must be positive.")
        if not 0 <= cls.TEMPERATURE <= 2:
            raise RuntimeError("TEMPERATURE must be between 0 and 2.")
        if cls.MAX_HISTORY_CHARS < 1000:
            raise RuntimeError("MAX_HISTORY_CHARS must be at least 1000.")
        Path(cls.DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)
        return True
