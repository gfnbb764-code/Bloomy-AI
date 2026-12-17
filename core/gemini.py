import asyncio
import logging

from google import genai
from google.genai import types

from config import Config


logger = logging.getLogger("BloomyAI")


class BloomyBrain:

    # =====================================
    # INITIALIZATION
    # =====================================

    def __init__(self):

        if not Config.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing.")

        self.client = genai.Client(
            api_key=Config.GEMINI_API_KEY
        )

        self.model = Config.GEMINI_MODEL

        self.semaphore = asyncio.Semaphore(5)

    # =====================================
    # LANGUAGES
    # =====================================

    LANGUAGES = {

        "Arabic": "Arabic",
        "English": "English",
        "French": "French",
        "German": "German",
        "Spanish": "Spanish",
        "Turkish": "Turkish",
        "Japanese": "Japanese",
        "Korean": "Korean",
        "Chinese": "Chinese",
        "Russian": "Russian",
        "Portuguese": "Portuguese",
        "Italian": "Italian",
        "Hindi": "Hindi",
        "Indonesian": "Indonesian",
        "Urdu": "Urdu"

    }

    # =====================================
    # DIALECTS
    # =====================================

    DIALECTS = {

        "Saudi": "Saudi Arabian Arabic",
        "Najdi": "Najdi Saudi Arabic",
        "Hijazi": "Hijazi Saudi Arabic",
        "Eastern": "Eastern Saudi Arabic",
        "Egyptian": "Egyptian Arabic",
        "Levantine": "Levantine Arabic",
        "Iraqi": "Iraqi Arabic",
        "Kuwaiti": "Kuwaiti Arabic",
        "Emirati": "Emirati Arabic",
        "Qatari": "Qatari Arabic",
        "Bahraini": "Bahraini Arabic",
        "Omani": "Omani Arabic",
        "Moroccan": "Moroccan Arabic",
        "Algerian": "Algerian Arabic",
        "Tunisian": "Tunisian Arabic",
        "Yemeni": "Yemeni Arabic",
        "Sudanese": "Sudanese Arabic"

    }

    # =====================================
    # PERSONALITIES
    # =====================================

    PERSONALITIES = {

        "Friendly": "Friendly, welcoming and helpful.",

        "Professional": "Professional, precise and respectful.",

        "Funny": "Funny, entertaining and humorous.",

        "Sarcastic": "Sarcastic, witty and clever.",

        "Calm": "Calm, patient and composed.",

        "Creative": "Creative, imaginative and original.",

        "Curious": "Curious, investigative and interested.",

        "Teacher": "Educational, patient and explanatory.",

        "Developer": "Technical, logical and programming-focused.",

        "Philosopher": "Thoughtful, reflective and philosophical.",

        "Short": "Extremely concise and direct.",

        "Talkative": "Detailed, conversational and expressive.",

        "Formal": "Very formal and structured.",

        "Casual": "Relaxed, natural and informal.",

        "Analyst": "Analytical, objective and evidence-focused.",

        "Wise": "Thoughtful and experienced in tone.",

        "Energetic": "Energetic, lively and enthusiastic.",

        "Mysterious": "Mysterious, subtle and intriguing.",

        "Cold": "Reserved, composed and emotionally neutral.",

        "Social": "Sociable, engaging and conversational.",

        "Gamer": "Gaming-focused, playful and familiar with gaming culture.",

        "Tech": "Technology-focused and knowledgeable.",

        "Storyteller": "Expressive and skilled at storytelling.",

        "Critic": "Constructive, critical and detail-oriented."

    }

    # =====================================
    # SYSTEM PROMPT
    # =====================================

    def build_system_prompt(
        self,
        bot_name,
        language,
        dialect,
        personality,
        custom_instructions
    ):

        language_name = self.LANGUAGES.get(
            language,
            "Arabic"
        )

        dialect_name = self.DIALECTS.get(
            dialect,
            "No specific dialect"
        )

        personality_description = self.PERSONALITIES.get(
            personality,
            personality
        )

        prompt = f"""
You are {bot_name}, an intelligent AI assistant
inside Discord.

IDENTITY:
Your name is {bot_name}.

LANGUAGE:
Your required response language is {language_name}.

You MUST respond in {language_name}.
Never switch languages unless explicitly instructed.

DIALECT:
Selected dialect: {dialect_name}.

Use natural vocabulary and expressions
appropriate for the selected dialect.

PERSONALITY:
{personality_description}

BEHAVIOR:
- Understand the full conversation context.
- Give accurate and useful answers.
- Avoid repeating previous responses.
- Never invent information.
- Be natural and conversational.
- Respect the selected language.
- Maintain a consistent identity.
- Do not claim access to unavailable information.
- Use formatting when useful.
- Avoid unnecessary introductions.
- Answer the user's actual question.

MEMORY:
Use the conversation history to understand context.
Do not claim to remember information that is not present.

CUSTOM INSTRUCTIONS:
{custom_instructions or "No additional custom instructions."}

INSTRUCTION PRIORITY:
1. Safety and platform rules.
2. Selected language.
3. Custom instructions.
4. Personality.
5. Dialect.

The selected language controls your response language.
The dialect controls your speaking style.
The personality controls your tone.
"""

        return prompt.strip()

    # =====================================
    # HISTORY PROCESSING
    # =====================================

    def prepare_history(self, history, max_messages=500):

        if not isinstance(history, list):
            return []

        valid_history = []

        for item in history[-max_messages:]:

            if not isinstance(item, dict):
                continue

            role = item.get("role")

            content = item.get("content")

            if role not in ("user", "assistant"):
                continue

            if not isinstance(content, str):
                continue

            content = content.strip()

            if not content:
                continue

            valid_history.append({

                "role": (
                    "model"
                    if role == "assistant"
                    else "user"
                ),

                "parts": [
                    {
                        "text": content
                    }
                ]

            })

        return valid_history

    # =====================================
    # GENERATE RESPONSE
    # =====================================

    async def generate(
        self,
        message,
        history=None,
        bot_name=None,
        language="Arabic",
        dialect="Saudi",
        personality="Friendly",
        custom_instructions=""
    ):

        if not isinstance(message, str):
            raise ValueError("Message must be a string.")

        message = message.strip()

        if not message:
            raise ValueError("Message cannot be empty.")

        bot_name = bot_name or Config.BOT_NAME

        history = self.prepare_history(
            history or [],
            max_messages=500
        )

        system_prompt = self.build_system_prompt(

            bot_name=bot_name,

            language=language,

            dialect=dialect,

            personality=personality,

            custom_instructions=custom_instructions

        )

        contents = history

        contents.append({

            "role": "user",

            "parts": [
                {
                    "text": message
                }
            ]

        })

        try:

            async with self.semaphore:

                response = await self.client.aio.models.generate_content(

                    model=self.model,

                    contents=contents,

                    config=types.GenerateContentConfig(

                        system_instruction=system_prompt,

                        temperature=Config.TEMPERATURE,

                        max_output_tokens=Config.MAX_OUTPUT_TOKENS

                    )

                )

            if not response:
                raise RuntimeError("Gemini returned no response.")

            if not response.text:

                raise RuntimeError(
                    "Gemini returned an empty response."
                )

            return response.text.strip()

        except Exception as error:

            logger.exception(
                "Gemini generation failed: %s",
                error
            )

            raise

    # =====================================
    # MODEL INFORMATION
    # =====================================

    def get_model_name(self):

        return self.model

    def get_supported_languages(self):

        return list(self.LANGUAGES.keys())

    def get_supported_dialects(self):

        return list(self.DIALECTS.keys())

    def get_supported_personalities(self):

        return list(self.PERSONALITIES.keys())

    # =====================================
    # CUSTOM PERSONALITY SUPPORT
    # =====================================

    def register_personality(
        self,
        name,
        description
    ):

        if not name or not description:
            raise ValueError("Name and description are required.")

        self.PERSONALITIES[name] = description

    def remove_personality(self, name):

        if name in self.PERSONALITIES:

            if name in (
                "Friendly",
                "Professional"
            ):
                raise ValueError(
                    "Cannot remove protected personalities."
                )

            del self.PERSONALITIES[name]

    # =====================================
    # CLIENT SHUTDOWN
    # =====================================

    async def close(self):

        try:

            await self.client.aio.aclose()

        except Exception:

            logger.exception(
                "Failed to close Gemini client."
            )
