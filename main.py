import discord
import re

from discord import app_commands
from discord.ext import commands

from config import Config

from core.memory import Memory
from core.gemini import BloomyBrain


# =====================================
# INITIALIZATION
# =====================================

memory = Memory()

brain = BloomyBrain()


intents = discord.Intents.default()

intents.message_content = True

intents.guilds = True

intents.messages = True


# =====================================
# BOT CLASS
# =====================================

class BloomyBot(commands.Bot):

    def __init__(self):

        super().__init__(

            command_prefix=commands.when_mentioned,

            intents=intents

        )

    async def setup_hook(self):

        synced = await self.tree.sync()

        print(
            f"[Bloomy] Synced {len(synced)} Slash Commands"
        )

    async def close(self):

        memory.close()

        await super().close()


bot = BloomyBot()


# =====================================
# READY EVENT
# =====================================

@bot.event
async def on_ready():

    print("=" * 45)

    print(f"{Config.BOT_NAME} is Online!")

    print(f"Bot ID: {bot.user.id}")

    print(f"Servers: {len(bot.guilds)}")

    print(f"Model: {Config.GEMINI_MODEL}")

    print("Language: Arabic")

    print("=" * 45)


# =====================================
# AI RESPONSE HANDLER
# =====================================

async def process_ai_message(
    message,
    user_message
):

    guild_id = message.guild.id

    user_id = message.author.id

    user_scope = memory.user_scope(
        guild_id,
        user_id
    )

    history = memory.get_history(
        guild_id,
        user_id
    )

    language = memory.get_language(
        guild_id,
        user_id
    )

    bot_name = memory.get_setting(
        user_scope,
        "bot_name",
        Config.BOT_NAME
    )

    personality = memory.get_setting(
        user_scope,
        "personality",
        Config.DEFAULT_PERSONALITY
    )

    dialect = memory.get_setting(
        user_scope,
        "dialect",
        Config.DEFAULT_DIALECT
    )

    instructions = memory.get_setting(
        user_scope,
        "instructions",
        ""
    )

    try:

        async with message.channel.typing():

            response = await brain.generate(

                message=user_message,

                history=history,

                bot_name=bot_name,

                language=language,

                dialect=dialect,

                personality=personality,

                custom_instructions=instructions

            )

        memory.add_message(
            guild_id,
            user_id,
            "user",
            user_message
        )

        memory.add_message(
            guild_id,
            user_id,
            "assistant",
            response
        )

        # Split long responses

        chunks = [

            response[i:i + Config.MAX_DISCORD_MESSAGE_LENGTH]

            for i in range(
                0,
                len(response),
                Config.MAX_DISCORD_MESSAGE_LENGTH
            )

        ]

        for chunk in chunks:

            await message.reply(
                chunk,
                mention_author=False
            )

    except Exception as error:

        print(
            f"[Bloomy AI Error] {type(error).__name__}: {error}"
        )

        await message.reply(
            "واجهت مشكلة أثناء معالجة طلبك. حاول مرة ثانية.",
            mention_author=False
        )


# =====================================
# MESSAGE LISTENER
# =====================================

@bot.event
async def on_message(message):

    if message.author.bot:
        return

    if not message.guild:
        return

    if not bot.user:
        return

    guild_id = message.guild.id

    # Check mention

    mentioned = bot.user in message.mentions

    # Check configured channel

    configured_channel = memory.get_bot_channel(
        guild_id
    )

    is_configured_channel = (
        configured_channel == message.channel.id
    )

    # Check auto reply setting

    auto_reply = memory.get_setting(
        memory.guild_scope(guild_id),
        "auto_reply",
        "true"
    )

    auto_reply_enabled = (
        auto_reply.lower() == "true"
    )

    should_reply = (

        mentioned

        or (

            is_configured_channel

            and auto_reply_enabled

        )

    )

    if not should_reply:
        return

    # Remove bot mention from message

    user_message = re.sub(
        rf"<@!?{bot.user.id}>",
        "",
        message.content
    ).strip()

    if not user_message:

        user_message = "مرحباً!"

    await process_ai_message(
        message,
        user_message
    )

    await bot.process_commands(message)


# =====================================
# CHAT SLASH COMMAND
# =====================================

@bot.tree.command(
    name="chat",
    description="Talk with Bloomy AI"
)
@app_commands.describe(
    message="Your message to Bloomy AI"
)
async def chat(
    interaction: discord.Interaction,
    message: str
):

    await interaction.response.defer(
        thinking=True
    )

    guild_id = interaction.guild_id or 0

    user_id = interaction.user.id

    user_scope = memory.user_scope(
        guild_id,
        user_id
    )

    history = memory.get_history(
        guild_id,
        user_id
    )

    try:

        response = await brain.generate(

            message=message,

            history=history,

            bot_name=memory.get_setting(
                user_scope,
                "bot_name",
                Config.BOT_NAME
            ),

            language=memory.get_language(
                guild_id,
                user_id
            ),

            dialect=memory.get_setting(
                user_scope,
                "dialect",
                Config.DEFAULT_DIALECT
            ),

            personality=memory.get_setting(
                user_scope,
                "personality",
                Config.DEFAULT_PERSONALITY
            ),

            custom_instructions=memory.get_setting(
                user_scope,
                "instructions",
                ""
            )

        )

        memory.add_message(
            guild_id,
            user_id,
            "user",
            message
        )

        memory.add_message(
            guild_id,
            user_id,
            "assistant",
            response
        )

        await interaction.followup.send(
            response[:Config.MAX_DISCORD_MESSAGE_LENGTH]
        )

        if len(response) > Config.MAX_DISCORD_MESSAGE_LENGTH:

            remaining = response[
                Config.MAX_DISCORD_MESSAGE_LENGTH:
            ]

            for i in range(
                0,
                len(remaining),
                Config.MAX_DISCORD_MESSAGE_LENGTH
            ):

                await interaction.followup.send(
                    remaining[
                        i:i + Config.MAX_DISCORD_MESSAGE_LENGTH
                    ]
                )

    except Exception as error:

        print(
            f"[Chat Command Error] {error}"
        )

        await interaction.followup.send(
            "حدث خطأ أثناء الاتصال بالذكاء الاصطناعي."
        )


# =====================================
# SETUP COMMAND
# =====================================

@bot.tree.command(
    name="setup",
    description="Configure Bloomy AI for this server"
)
@app_commands.describe(
    channel="Choose the channel where Bloomy automatically replies"
)
@app_commands.checks.has_permissions(
    manage_guild=True
)
async def setup(
    interaction: discord.Interaction,
    channel: discord.TextChannel
):

    guild_id = interaction.guild_id

    memory.set_bot_channel(
        guild_id,
        channel.id
    )

    memory.set_setting(
        memory.guild_scope(guild_id),
        "auto_reply",
        "true"
    )

    embed = discord.Embed(

        title="🌸 Bloomy AI Setup",

        description=(
            "تم إعداد Bloomy AI بنجاح!\n\n"
            f"**روم المحادثات:** {channel.mention}\n"
            "**الرد بالمنشن:** مفعل في جميع الرومات\n"
            "**الرد التلقائي:** مفعل في الروم المحدد\n"
        ),

        color=discord.Color.from_rgb(
            120,
            90,
            255
        )

    )

    embed.set_footer(
        text="Bloomy AI Configuration System"
    )

    await interaction.response.send_message(
        embed=embed,
        ephemeral=True
    )


# =====================================
# LANGUAGE COMMAND
# =====================================

@bot.tree.command(
    name="language",
    description="Change your Bloomy AI response language"
)
@app_commands.describe(
    language="Choose your preferred language"
)
@app_commands.choices(
    language=[

        app_commands.Choice(
            name="العربية",
            value="Arabic"
        ),

        app_commands.Choice(
            name="English",
            value="English"
        ),

        app_commands.Choice(
            name="Français",
            value="French"
        ),

        app_commands.Choice(
            name="Deutsch",
            value="German"
        ),

        app_commands.Choice(
            name="Español",
            value="Spanish"
        ),

        app_commands.Choice(
            name="Türkçe",
            value="Turkish"
        ),

        app_commands.Choice(
            name="日本語",
            value="Japanese"
        ),

        app_commands.Choice(
            name="한국어",
            value="Korean"
        ),

        app_commands.Choice(
            name="中文",
            value="Chinese"
        ),

        app_commands.Choice(
            name="Русский",
            value="Russian"
        ),

        app_commands.Choice(
            name="Português",
            value="Portuguese"
        ),

        app_commands.Choice(
            name="Italiano",
            value="Italian"
        ),

        app_commands.Choice(
            name="हिन्दी",
            value="Hindi"
        ),

        app_commands.Choice(
            name="Bahasa Indonesia",
            value="Indonesian"
        ),

        app_commands.Choice(
            name="اردو",
            value="Urdu"
        )

    ]
)
async def language(
    interaction: discord.Interaction,
    language: app_commands.Choice[str]
):

    guild_id = interaction.guild_id or 0

    user_id = interaction.user.id

    memory.set_language(
        guild_id,
        user_id,
        language.value
    )

    await interaction.response.send_message(

        f"🌸 تم تغيير لغة Bloomy AI إلى **{language.name}**.\n"
        "سيتم تطبيق اللغة على ردوده القادمة.",

        ephemeral=True

    )


# =====================================
# CLEAR MEMORY COMMAND
# =====================================

@bot.tree.command(
    name="clear",
    description="Clear your Bloomy AI conversation memory"
)
async def clear(
    interaction: discord.Interaction
):

    guild_id = interaction.guild_id or 0

    user_id = interaction.user.id

    memory.clear_history(
        guild_id,
        user_id
    )

    await interaction.response.send_message(
        "🧠 تم مسح ذاكرتك المحادثية بنجاح.",
        ephemeral=True
    )


# =====================================
# PING COMMAND
# =====================================

@bot.tree.command(
    name="ping",
    description="Check Bloomy AI latency"
)
async def ping(
    interaction: discord.Interaction
):

    latency = round(
        bot.latency * 1000
    )

    embed = discord.Embed(

        title="🌸 Bloomy AI Status",

        description=(
            f"**Latency:** `{latency}ms`\n"
            f"**Servers:** `{len(bot.guilds)}`\n"
            f"**Status:** Online"
        ),

        color=discord.Color.green()

    )

    await interaction.response.send_message(
        embed=embed
    )


# =====================================
# PROFILE COMMAND
# =====================================

@bot.tree.command(
    name="profile",
    description="View your Bloomy AI configuration"
)
async def profile(
    interaction: discord.Interaction
):

    guild_id = interaction.guild_id or 0

    user_id = interaction.user.id

    scope = memory.user_scope(
        guild_id,
        user_id
    )

    language = memory.get_language(
        guild_id,
        user_id
    )

    personality = memory.get_setting(
        scope,
        "personality",
        Config.DEFAULT_PERSONALITY
    )

    dialect = memory.get_setting(
        scope,
        "dialect",
        Config.DEFAULT_DIALECT
    )

    bot_name = memory.get_setting(
        scope,
        "bot_name",
        Config.BOT_NAME
    )

    count = memory.get_message_count(
        guild_id,
        user_id
    )

    embed = discord.Embed(

        title="🌸 Your Bloomy AI Profile",

        color=discord.Color.from_rgb(
            120,
            90,
            255
        )

    )

    embed.add_field(
        name="Bot Name",
        value=bot_name,
        inline=True
    )

    embed.add_field(
        name="Language",
        value=language,
        inline=True
    )

    embed.add_field(
        name="Personality",
        value=personality,
        inline=True
    )

    embed.add_field(
        name="Dialect",
        value=dialect,
        inline=True
    )

    embed.add_field(
        name="Memory",
        value=f"{count}/50 messages",
        inline=True
    )

    await interaction.response.send_message(
        embed=embed,
        ephemeral=True
    )


# =====================================
# ERROR HANDLING
# =====================================

@setup.error
async def setup_error(
    interaction: discord.Interaction,
    error
):

    if isinstance(
        error,
        app_commands.MissingPermissions
    ):

        message = (
            "ليس لديك صلاحية Manage Server "
            "لتعديل إعدادات Bloomy."
        )

    else:

        print(f"[Setup Error] {error}")

        message = "حدث خطأ أثناء إعداد البوت."

    if interaction.response.is_done():

        await interaction.followup.send(
            message,
            ephemeral=True
        )

    else:

        await interaction.response.send_message(
            message,
            ephemeral=True
        )


# =====================================
# START BOT
# =====================================

if __name__ == "__main__":

    bot.run(Config.DISCORD_TOKEN)
