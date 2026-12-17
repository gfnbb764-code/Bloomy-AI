import os
from pathlib import Path

from dotenv import load_dotenv


# =====================================
# ENVIRONMENT
# =====================================

load_dotenv()


class Config:

    # =====================================
    # API KEYS
    # =====================================

    DISCORD_TOKEN = os.getenv(
        "DISCORD_TOKEN", ""
    ).strip()

    GEMINI_API_KEY = os.getenv(
        "GEMINI_API_KEY", ""
    ).strip()

    # =====================================
    # GEMINI
    # =====================================

    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    ).strip()

    GEMINI_TIMEOUT_SECONDS = int(
        os.getenv("GEMINI_TIMEOUT_SECONDS", "45")
    )

    MAX_OUTPUT_TOKENS = int(
        os.getenv("MAX_OUTPUT_TOKENS", "1200")
    )

    TEMPERATURE = float(
        os.getenv("TEMPERATURE", "0.8")
    )

    # =====================================
    # BOT SETTINGS
    # =====================================

    BOT_NAME = os.getenv(
        "BOT_NAME",
        "Bloomy AI"
    ).strip()

    # =====================================
    # DATABASE
    # =====================================

    DATABASE_PATH = os.getenv(
        "DATABASE_PATH",
        "data/bloomy.db"
    ).strip()

    # =====================================
    # MEMORY SYSTEM
    # =====================================

    MEMORY_LIMITS = {
        "short": 10,
        "normal": 50,
        "long": 200,
        "professional": 500,

        # Compatibility alias
        "complex": 500
    }

    DEFAULT_MEMORY_MODE = "normal"

    # =====================================
    # DEFAULT PERSONALITY
    # =====================================

    DEFAULT_LANGUAGE = "Arabic"

    DEFAULT_DIALECT = "Saudi"

    DEFAULT_PERSONALITY = "Friendly"

    # =====================================
    # DISCORD
    # =====================================

    DISCORD_MESSAGE_LIMIT = 1900

    # Compatibility with older main.py
    MAX_DISCORD_MESSAGE_LENGTH = DISCORD_MESSAGE_LIMIT

    # =====================================
    # VALIDATION
    # =====================================

    @classmethod
    def validate(cls):

        missing = []

        required = {
            "DISCORD_TOKEN": cls.DISCORD_TOKEN,
            "GEMINI_API_KEY": cls.GEMINI_API_KEY
        }

        for key, value in required.items():

            if not value:
                missing.append(key)

        if missing:

            raise RuntimeError(
                "Missing environment variables: "
                + ", ".join(missing)
            )

        if not cls.GEMINI_MODEL:
            raise RuntimeError("GEMINI_MODEL cannot be empty.")

        if cls.MAX_OUTPUT_TOKENS < 1:
            raise RuntimeError("MAX_OUTPUT_TOKENS must be positive.")

        if not 0 <= cls.TEMPERATURE <= 2:
            raise RuntimeError("TEMPERATURE must be between 0 and 2.")

        if cls.GEMINI_TIMEOUT_SECONDS < 1:
            raise RuntimeError("GEMINI_TIMEOUT_SECONDS must be positive.")

        if cls.DISCORD_MESSAGE_LIMIT < 100:
            raise RuntimeError("Invalid Discord message limit.")

        return True

    # =====================================
    # DIRECTORY SETUP
    # =====================================

    @classmethod
    def initialize_directories(cls):

        database_directory = Path(cls.DATABASE_PATH).parent

        database_directory.mkdir(
            parents=True,
            exist_ok=True
        )


# =====================================
# INITIALIZE
# =====================================

Config.initialize_directories()
