import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def _env_int(name, default):
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise RuntimeError(f"{name} must be a whole number, got: {raw!r}")


def _env_float(name, default):
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise RuntimeError(f"{name} must be a number, got: {raw!r}")


def _env_bool(name, default):
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise RuntimeError(f"{name} must be true or false, got: {raw!r}")


def _env_list(name, default):
    raw = os.getenv(name, "").strip()
    if not raw:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


class Config:
    DISCORD_TOKEN = os.getenv("DISCORD_TOKEN", "").strip()

    # --- AI provider selection -------------------------------------------
    # cloudflare (default, works with the existing 3.5 .env), gemini,
    # groq, or auto (try every configured provider in order:
    # Cloudflare -> Groq -> Gemini, falling back on quota/errors).
    AI_PROVIDER = os.getenv("AI_PROVIDER", "cloudflare").strip().lower()

    # Cloudflare Workers AI (free: 10,000 Neurons/day).
    CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    # gpt-oss-120b: OpenAI's famous open model, smartest free text option
    # on Cloudflare (~270 typical requests/day within the free Neurons).
    CF_MODEL = os.getenv("CF_MODEL", "@cf/openai/gpt-oss-120b").strip()
    # Images need a vision model; Gemma 4 sees images, gpt-oss does not.
    CF_VISION_MODEL = os.getenv(
        "CF_VISION_MODEL", "@cf/google/gemma-4-26b-a4b-it"
    ).strip()
    CF_FALLBACK_MODELS = _env_list(
        "CF_FALLBACK_MODELS",
        ["@cf/qwen/qwen3.8-27b", "@cf/openai/gpt-oss-20b"],
    )
    CF_VISION_FALLBACK_MODELS = _env_list(
        "CF_VISION_FALLBACK_MODELS",
        ["@cf/meta/llama-4-scout-17b-16e-instruct"],
    )
    CF_TIMEOUT_SECONDS = _env_int("CF_TIMEOUT_SECONDS", 90)
    # Image generation via Cloudflare Workers AI REST (free Neurons apply).
    CF_IMAGE_MODEL = os.getenv(
        "CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell"
    ).strip()
    CF_IMAGE_STEPS = _env_int("CF_IMAGE_STEPS", 4)

    # Optional: Google Gemini (free tier, strongest model, tiny daily cap,
    # Google may use free-tier prompts to improve its products).
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
    GEMINI_FALLBACK_MODELS = _env_list("GEMINI_FALLBACK_MODELS", [])


    # Optional: Groq (free, very fast, ~30 RPM / 1000 req/day / 200k tokens/day).
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    GROQ_VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "").strip()
    GROQ_FALLBACK_MODELS = _env_list(
        "GROQ_FALLBACK_MODELS", ["qwen/qwen3.8-27b"]
    )

    AI_TIMEOUT_SECONDS = _env_int("AI_TIMEOUT_SECONDS", CF_TIMEOUT_SECONDS)
    AI_MAX_RETRIES = _env_int("AI_MAX_RETRIES", 1)  # 5.5 CPU guard

    # Natural requests in normal chat (no slash command needed):
    # «سو صورة قطة» -> FLUX image, «وش آخر أخبار اليوم؟» -> web search.
    AUTO_IMAGE = _env_bool("AUTO_IMAGE", True)
    AUTO_SEARCH = _env_bool("AUTO_SEARCH", True)
    # Optional cheap LLM classification for ambiguous messages only.
    # Default off to save the free quota; heuristics handle clear cases.
    AUTO_INTENT_LLM = _env_bool("AUTO_INTENT_LLM", False)

    # Natural-language server management («سو روم اسمه ألعاب») for the
    # guild owner / Administrator members only, with confirmation for
    # destructive actions. See core/server_admin.py for the safety model.
    SERVER_MANAGEMENT = _env_bool("SERVER_MANAGEMENT", True)

    # Auto-reactions on messages Bloomy engages with (sentiment/topic),
    # plus 👍/👎 feedback seeds on its own AI replies (counted in /stats).
    REACTIONS_ENABLED = _env_bool("REACTIONS_ENABLED", True)
    REACTION_CHANCE = _env_float("REACTION_CHANCE", 0.7)
    REACTION_COOLDOWN_SECONDS = _env_float("REACTION_COOLDOWN_SECONDS", 60)
    FEEDBACK_REACTIONS = _env_bool("FEEDBACK_REACTIONS", True)

    # No artificial reply delays: model/network latency is the real bottleneck.
    GROUP_CONTEXT_MESSAGES = 12
    MAX_OUTPUT_TOKENS = _env_int("MAX_OUTPUT_TOKENS", 400)
    TEMPERATURE = _env_float("TEMPERATURE", 0.8)


    # --- 5.0 features ---------------------------------------------------
    CHECKIN_ENABLED = _env_bool("CHECKIN_ENABLED", True)
    CHECKIN_MIN_HOURS = _env_float("CHECKIN_MIN_HOURS", 4)
    CHECKIN_MAX_HOURS = _env_float("CHECKIN_MAX_HOURS", 10)
    CHECKIN_QUIET_START = _env_int("CHECKIN_QUIET_START", 1)
    CHECKIN_QUIET_END = _env_int("CHECKIN_QUIET_END", 8)
    CHECKIN_DAILY_CAP = _env_int("CHECKIN_DAILY_CAP", 3)
    CHECKIN_LLM = _env_bool("CHECKIN_LLM", False)
    REMINDERS_ENABLED = _env_bool("REMINDERS_ENABLED", True)
    WELCOME_ENABLED = _env_bool("WELCOME_ENABLED", True)
    XP_ENABLED = _env_bool("XP_ENABLED", True)
    XP_PER_MESSAGE = _env_int("XP_PER_MESSAGE", 15)
    XP_COOLDOWN_SECONDS = _env_float("XP_COOLDOWN_SECONDS", 60)
    AUTOMOD_DEFAULT = _env_bool("AUTOMOD_DEFAULT", False)
    FACTS_ENABLED = _env_bool("FACTS_ENABLED", True)
    # Simple chat may use a faster model; hard questions keep the strongest.
    CF_FAST_MODEL = os.getenv("CF_FAST_MODEL", "").strip()

    # --- 5.1 voice music --------------------------------------------------
    MUSIC_ENABLED = _env_bool("MUSIC_ENABLED", True)
    # 5.6 hard cap: stale .env (180 live) must never raise idle past 60.
    MUSIC_IDLE_SECONDS = min(60, max(10, _env_int("MUSIC_IDLE_SECONDS", 60)))
    MUSIC_DEFAULT_VOLUME = _env_int("MUSIC_DEFAULT_VOLUME", 50)  # percent
    MUSIC_MAX_QUEUE = _env_int("MUSIC_MAX_QUEUE", 20)  # 5.5 CPU guard
    FFMPEG_PATH = os.getenv("FFMPEG_PATH", "ffmpeg").strip() or "ffmpeg"

    BOT_NAME = os.getenv("BOT_NAME", "Bloomy AI").strip()
    DATABASE_PATH = os.getenv("DATABASE_PATH", "data/bloomy.db")

    DEFAULT_LANGUAGE = "Arabic"
    DEFAULT_DIALECT = "Saudi"
    DEFAULT_PERSONALITY = "Friendly"
    DEFAULT_MEMORY_MODE = "normal"

    MAX_HISTORY_CHARS = _env_int("MAX_HISTORY_CHARS", 6000)
    MAX_HISTORY_MESSAGES = _env_int("MAX_HISTORY_MESSAGES", 16)
    # 5.2 parallel group chat: NO queue. Members are answered
    # concurrently; this is only a high global safety cap. Overflow is
    # answered gracefully (try again), never parked in a long queue.
    # (MAX_CONCURRENT_AI_REQUESTS / MAX_QUEUED_PER_CHANNEL are retired.)
    MAX_CONCURRENT_CHATS = _env_int("MAX_CONCURRENT_CHATS", 6)  # 5.5 CPU guard (was 20)
    # Fairness: one member cannot hog every slot.
    MAX_INFLIGHT_PER_USER = _env_int("MAX_INFLIGHT_PER_USER", 2)  # 5.5 CPU guard
    # Short per-user anti-spam cooldown only (not a queue).
    USER_COOLDOWN_SECONDS = _env_float("USER_COOLDOWN_SECONDS", 1)
    MAX_IMAGE_BYTES = 8 * 1024 * 1024
    DISCORD_MESSAGE_LIMIT = 1900

    MEMORY_LIMITS = {
        "short": 30, "normal": 80, "long": 150,
        "extra_long": 220, "professional": 220, "complex": 220,
    }

    @classmethod
    def configured_providers(cls):
        providers = []
        if cls.CLOUDFLARE_API_TOKEN and cls.CLOUDFLARE_ACCOUNT_ID:
            providers.append("cloudflare")
        if cls.GROQ_API_KEY:
            providers.append("groq")
        if cls.GEMINI_API_KEY:
            providers.append("gemini")
        return providers

    @classmethod
    def validate(cls):
        if not cls.DISCORD_TOKEN:
            raise RuntimeError("Missing environment variable: DISCORD_TOKEN")
        if cls.AI_PROVIDER not in ("cloudflare", "gemini", "groq", "auto"):
            raise RuntimeError(
                "AI_PROVIDER must be one of: cloudflare, gemini, groq, auto"
            )
        configured = cls.configured_providers()
        if cls.AI_PROVIDER == "auto":
            if not configured:
                raise RuntimeError(
                    "AI_PROVIDER=auto but no provider is configured. Set "
                    "CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID, "
                    "GROQ_API_KEY, or GEMINI_API_KEY."
                )
        elif cls.AI_PROVIDER not in configured:
            hints = {
                "cloudflare": "CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID",
                "gemini": "GEMINI_API_KEY",
                "groq": "GROQ_API_KEY",
            }
            raise RuntimeError(
                f"AI_PROVIDER={cls.AI_PROVIDER} but {hints[cls.AI_PROVIDER]} "
                "is not set in .env."
            )
        if not 1 <= cls.CF_IMAGE_STEPS <= 8:
            raise RuntimeError("CF_IMAGE_STEPS must be between 1 and 8.")
        if not cls.CF_MODEL or not cls.CF_VISION_MODEL:
            raise RuntimeError("CF_MODEL and CF_VISION_MODEL cannot be empty.")
        if cls.AI_TIMEOUT_SECONDS < 1 or cls.MAX_OUTPUT_TOKENS < 1:
            raise RuntimeError("Timeout and output token limit must be positive.")
        if not 0 <= cls.AI_MAX_RETRIES <= 5:
            raise RuntimeError("AI_MAX_RETRIES must be between 0 and 5.")
        if cls.MAX_CONCURRENT_CHATS < 1 or cls.MAX_INFLIGHT_PER_USER < 1:
            raise RuntimeError("Concurrency limits must be positive.")
        if cls.USER_COOLDOWN_SECONDS < 0:
            raise RuntimeError("USER_COOLDOWN_SECONDS cannot be negative.")
        if not 0 <= cls.TEMPERATURE <= 2:
            raise RuntimeError("TEMPERATURE must be between 0 and 2.")
        if cls.MAX_HISTORY_CHARS < 1000:
            raise RuntimeError("MAX_HISTORY_CHARS must be at least 1000.")
        Path(cls.DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)
        return True
