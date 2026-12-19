import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    DISCORD_TOKEN = os.getenv("DISCORD_TOKEN", "").strip()
    CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    CF_MODEL = os.getenv(
        "CF_MODEL", "@cf/google/gemma-4-26b-a4b-it"
    ).strip()
    CF_TIMEOUT_SECONDS = int(os.getenv("CF_TIMEOUT_SECONDS", "90"))

    # No artificial reply delays: the API response is sent as soon as it is ready.
    GROUP_CONTEXT_MESSAGES = 8
    MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "1200"))
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.8"))

    BOT_NAME = os.getenv("BOT_NAME", "Bloomy AI").strip()
    DATABASE_PATH = os.getenv("DATABASE_PATH", "data/bloomy.db")

    DEFAULT_LANGUAGE = "Auto"
    DEFAULT_DIALECT = "Saudi"
    DEFAULT_PERSONALITY = "Friendly"
    DEFAULT_MEMORY_MODE = "normal"

    # Prompt context limits are separate from the larger SQLite memory retention.
    # New names ensure old .env files cannot accidentally restore huge prompts.
    MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "10000"))
    MAX_CONTEXT_MESSAGES = int(os.getenv("MAX_CONTEXT_MESSAGES", "16"))
    MAX_HISTORY_CHARS = int(os.getenv("MAX_HISTORY_CHARS", "10000"))
    MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "16"))
    MAX_CONCURRENT_AI_REQUESTS = int(os.getenv("MAX_CONCURRENT_AI_REQUESTS", "2"))
    MAX_QUEUED_PER_CHANNEL = int(os.getenv("MAX_QUEUED_PER_CHANNEL", "6"))
    MAX_IMAGE_BYTES = 8 * 1024 * 1024
    DISCORD_MESSAGE_LIMIT = 1900

    MEMORY_LIMITS = {
        "short": 30, "normal": 80, "long": 150,
        "extra_long": 220, "professional": 220, "complex": 220,
    }

    @classmethod
    def validate(cls):
        missing = []
        for name in ("DISCORD_TOKEN", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"):
            if not getattr(cls, name):
                missing.append(name)
        if missing:
            raise RuntimeError("Missing environment variables: " + ", ".join(missing))
        if not cls.CF_MODEL:
            raise RuntimeError("CF_MODEL cannot be empty.")
        if cls.CF_TIMEOUT_SECONDS < 1 or cls.MAX_OUTPUT_TOKENS < 1:
            raise RuntimeError("Timeout and output token limit must be positive.")
        if cls.MAX_CONCURRENT_AI_REQUESTS < 1 or cls.MAX_QUEUED_PER_CHANNEL < 1:
            raise RuntimeError("Concurrency and queue limits must be positive.")
        if not 0 <= cls.TEMPERATURE <= 2:
            raise RuntimeError("TEMPERATURE must be between 0 and 2.")
        if cls.MAX_HISTORY_CHARS < 1000 or cls.MAX_CONTEXT_CHARS < 1000:
            raise RuntimeError("History/context character limits must be at least 1000.")
        if cls.MAX_CONTEXT_MESSAGES < 2:
            raise RuntimeError("MAX_CONTEXT_MESSAGES must be at least 2.")
        Path(cls.DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)
        return True
