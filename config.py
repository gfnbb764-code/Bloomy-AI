import os
from dotenv import load_dotenv

load_dotenv()


class Config:

    # Discord
    DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")

    # Google Gemini
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

    # Bot Identity
    BOT_NAME = os.getenv(
        "BOT_NAME",
        "Bloomy AI"
    )

    BOT_VERSION = "1.0.0"

    # Memory
    MEMORY_LIMIT = 50

    # AI Settings
    MAX_OUTPUT_TOKENS = 1200

    TEMPERATURE = 0.8

    # Default language
    DEFAULT_LANGUAGE = "Arabic"

    # Default personality
    DEFAULT_PERSONALITY = "Friendly"

    # Default dialect
    DEFAULT_DIALECT = "Saudi"

    # Database
    DATABASE_PATH = "data/bloomy.db"

    # Discord Settings
    ENABLE_MENTIONS = True

    ENABLE_CHANNEL_AUTO_REPLY = True

    # Response Settings
    MAX_DISCORD_MESSAGE_LENGTH = 1900

    @classmethod
    def validate(cls):

        missing = []

        if not cls.DISCORD_TOKEN:
            missing.append("DISCORD_TOKEN")

        if not cls.GEMINI_API_KEY:
            missing.append("GEMINI_API_KEY")

        if missing:

            raise RuntimeError(
                "Missing environment variables: "
                + ", ".join(missing)
            )


Config.validate()
