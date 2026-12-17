from google import genai
from google.genai import types

from config import Config


class BloomyBrain:

    def __init__(self):

        self.client = genai.Client(
            api_key=Config.GEMINI_API_KEY
        )

        self.model = Config.GEMINI_MODEL

    # -----------------------------
    # Language Configuration
    # -----------------------------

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

    # -----------------------------
    # Personality Configuration
    # -----------------------------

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

    # -----------------------------
    # System Prompt
    # -----------------------------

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
            self.PERSONALITIES["Friendly"]
        )

        prompt = f"""
You are {bot_name}, an intelligent AI assistant
inside Discord.

IDENTITY:
Your name is {bot_name}.

LANGUAGE:
Your required response language is {language_name}.

IMPORTANT:
You MUST respond in {language_name}.
Do not switch languages just because the user writes
in another language.

DIALECT:
Your selected dialect is {dialect_name}.

If the selected dialect is relevant to the response,
use its natural vocabulary and expressions.

PERSONALITY:
{personality_description}

BEHAVIOR:
- Understand the full conversation context.
- Give accurate and useful answers.
- Avoid repeating previous responses.
- Do not invent information.
- Be natural and conversational.
- Respect the user's selected language.
- Keep your identity consistent.
- Do not claim access to unavailable information.
- Use formatting when it improves readability.

CUSTOM INSTRUCTIONS:
{custom_instructions or "No additional custom instructions."}

LANGUAGE PRIORITY:
The selected language is mandatory.
The dialect is an additional speaking style.
The personality controls your tone, not your language.
"""

        return prompt

    # -----------------------------
    # Generate Response
    # -----------------------------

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

        history = history or []

        bot_name = bot_name or Config.BOT_NAME

        system_prompt = self.build_system_prompt(
            bot_name=bot_name,
            language=language,
            dialect=dialect,
            personality=personality,
            custom_instructions=custom_instructions
        )

        contents = []

        for item in history:

            role = item.get("role")

            content = item.get("content", "")

            if not content:
                continue

            contents.append({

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

        contents.append({

            "role": "user",

            "parts": [
                {
                    "text": message
                }
            ]

        })

        response = await self.client.aio.models.generate_content(

            model=self.model,

            contents=contents,

            config=types.GenerateContentConfig(

                system_instruction=system_prompt,

                temperature=Config.TEMPERATURE,

                max_output_tokens=Config.MAX_OUTPUT_TOKENS

            )

        )

        if not response.text:

            raise RuntimeError(
                "Gemini returned an empty response."
            )

        return response.text.strip()

    # -----------------------------
    # Model Information
    # -----------------------------

    def get_model_name(self):

        return self.model

    def get_supported_languages(self):

        return list(self.LANGUAGES.keys())

    def get_supported_dialects(self):

        return list(self.DIALECTS.keys())

    def get_supported_personalities(self):

        return list(self.PERSONALITIES.keys())
