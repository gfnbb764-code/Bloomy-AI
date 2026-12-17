import discord
import re
import json
import asyncio
import traceback

from discord import app_commands
from discord.ext import commands

from config import Config
from core.memory import Memory
from core.gemini import BloomyBrain


# ==========================================
# BLOOMY AI V1.2
# ==========================================

memory = Memory()
brain = BloomyBrain()

intents = discord.Intents.default()
intents.message_content = True
intents.guilds = True
intents.messages = True


# ==========================================
# MEMORY MODES
# ==========================================

MEMORY_MODES = {
    "short": {
        "name": "ذاكرة قصيرة",
        "limit": 10
    },
    "normal": {
        "name": "ذاكرة عادية",
        "limit": 50
    },
    "long": {
        "name": "ذاكرة طويلة",
        "limit": 200
    },
    "professional": {
        "name": "ذاكرة معقدة احترافية",
        "limit": 500
    }
}


# ==========================================
# DEFAULT PERSONALITIES
# ==========================================

DEFAULT_PERSONALITIES = {
    "Friendly": "ودود واجتماعي ومتعاون.",
    "Funny": "كوميدي وخفيف دم ويحب المزاح.",
    "Sarcastic": "ساخر وذكي ويستخدم التعليقات الطريفة.",
    "Professional": "احترافي ورسمي ودقيق.",
    "Creative": "مبدع ويقدم أفكاراً جديدة.",
    "Teacher": "معلم صبور يشرح المعلومات.",
    "Developer": "مبرمج خبير بالتقنيات والبرمجة.",
    "Philosopher": "فيلسوف يحب التفكير والتحليل.",
    "Analyst": "محلل منطقي ودقيق.",
    "Curious": "فضولي ويحب استكشاف المواضيع.",
    "Calm": "هادئ ومتزن.",
    "Talkative": "اجتماعي ويحب التفاصيل.",
    "Short": "مختصر ومباشر.",
    "Formal": "رسمي جداً.",
    "Casual": "عفوي ويتحدث بطريقة طبيعية.",
    "Gamer": "لاعب يحب الألعاب والتقنيات.",
    "Wise": "حكيم ويقدم نصائح متزنة.",
    "Mysterious": "غامض ومثير للاهتمام.",
    "Cold": "هادئ وقليل التعبير.",
    "Energetic": "حيوي ونشيط.",
    "Tech": "خبير بالتكنولوجيا.",
    "Storyteller": "راوي قصص مبدع.",
    "Critic": "ناقد ويحلل التفاصيل.",
    "Social": "اجتماعي ويحب النقاش."
}


# ==========================================
# BOT CLASS
# ==========================================

class BloomyBot(commands.Bot):

    def __init__(self):

        super().__init__(
            command_prefix=commands.when_mentioned,
            intents=intents
        )

    async def setup_hook(self):

        synced = await self.tree.sync()

        print(
            f"[Bloomy] Synced {len(synced)} commands"
        )

    async def close(self):

        memory.close()

        await super().close()


bot = BloomyBot()


# ==========================================
# DATABASE HELPERS
# ==========================================

def guild_scope(guild_id):

    return memory.guild_scope(guild_id)


def user_scope(guild_id, user_id):

    return memory.user_scope(guild_id, user_id)


def get_user_setting(guild_id, user_id, key, default=None):

    return memory.get_setting(
        user_scope(guild_id, user_id),
        key,
        default
    )


def set_user_setting(guild_id, user_id, key, value):

    memory.set_setting(
        user_scope(guild_id, user_id),
        key,
        value
    )


def get_guild_setting(guild_id, key, default=None):

    return memory.get_setting(
        guild_scope(guild_id),
        key,
        default
    )


def set_guild_setting(guild_id, key, value):

    memory.set_setting(
        guild_scope(guild_id),
        key,
        value
    )


def is_admin(interaction):

    if not interaction.guild:
        return False

    permissions = interaction.user.guild_permissions

    return (
        permissions.administrator
        or permissions.manage_guild
    )


async def require_admin(interaction):

    if not is_admin(interaction):

        await interaction.response.send_message(
            "⛔ هذا الأمر مخصص للإدارة فقط.",
            ephemeral=True
        )

        return False

    return True


# ==========================================
# PERSONALITY DATABASE
# ==========================================

def get_custom_personalities(guild_id):

    raw = get_guild_setting(
        guild_id,
        "custom_personalities",
        "{}"
    )

    try:
        return json.loads(raw)

    except (json.JSONDecodeError, TypeError):

        return {}


def save_custom_personalities(guild_id, personalities):

    set_guild_setting(
        guild_id,
        "custom_personalities",
        json.dumps(
            personalities,
            ensure_ascii=False
        )
    )


def get_personality_description(
    guild_id,
    personality_name
):

    custom = get_custom_personalities(guild_id)

    if personality_name in custom:

        return custom[personality_name]

    return DEFAULT_PERSONALITIES.get(
        personality_name
    )


# ==========================================
# READY EVENT
# ==========================================

@bot.event
async def on_ready():

    print("=" * 45)

    print(f"{Config.BOT_NAME} is Online!")

    print(f"Bot ID: {bot.user.id}")

    print(f"Servers: {len(bot.guilds)}")

    print(f"Model: {Config.GEMINI_MODEL}")

    print("Default Language: Arabic")

    print("=" * 45)


# ==========================================
# AI PROCESSOR
# ==========================================

async def process_ai_message(message, user_message):

    guild_id = message.guild.id
    user_id = message.author.id

    scope = user_scope(guild_id, user_id)

    language = memory.get_language(
        guild_id,
        user_id
    )

    bot_name = get_user_setting(
        guild_id,
        user_id,
        "bot_name",
        Config.BOT_NAME
    )

    personality = get_user_setting(
        guild_id,
        user_id,
        "personality",
        Config.DEFAULT_PERSONALITY
    )

    dialect = get_user_setting(
        guild_id,
        user_id,
        "dialect",
        Config.DEFAULT_DIALECT
    )

    instructions = get_user_setting(
        guild_id,
        user_id,
        "instructions",
        ""
    )

    memory_mode = get_user_setting(
        guild_id,
        user_id,
        "memory_mode",
        "normal"
    )

    mode_config = MEMORY_MODES.get(
        memory_mode,
        MEMORY_MODES["normal"]
    )

    history = memory.get_history(
        guild_id,
        user_id
    )

    # Limit context sent to Gemini.
    # Persistent storage limits are managed by memory.py.

    history = history[-mode_config["limit"]:]

    personality_description = get_personality_description(
        guild_id,
        personality
    )

    if personality_description:

        instructions = (
            instructions
            + "\n\nPERSONALITY:\n"
            + personality_description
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

        chunks = [
            response[i:i + 1900]
            for i in range(0, len(response), 1900)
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

        traceback.print_exc()

        await message.reply(
            "حدث خطأ أثناء معالجة طلبك. حاول مرة ثانية.",
            mention_author=False
        )


# ==========================================
# MESSAGE LISTENER
# ==========================================

@bot.event
async def on_message(message):

    if message.author.bot:
        return

    if not message.guild:
        return

    if not bot.user:
        return

    guild_id = message.guild.id

    mentioned = bot.user in message.mentions

    configured_channel = memory.get_bot_channel(
        guild_id
    )

    is_configured_channel = (
        configured_channel == message.channel.id
    )

    auto_reply = get_guild_setting(
        guild_id,
        "auto_reply",
        "true"
    )

    auto_reply_enabled = (
        str(auto_reply).lower() == "true"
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


# ==========================================
# SLASH COMMAND: CHAT
# ==========================================

@bot.tree.command(
    name="chat",
    description="Talk with Bloomy AI"
)
@app_commands.describe(
    message="Your message"
)
async def chat(interaction, message: str):

    await interaction.response.defer(
        thinking=True
    )

    guild_id = interaction.guild_id or 0
    user_id = interaction.user.id

    scope = user_scope(guild_id, user_id)

    try:

        history = memory.get_history(
            guild_id,
            user_id
        )

        mode = get_user_setting(
            guild_id,
            user_id,
            "memory_mode",
            "normal"
        )

        limit = MEMORY_MODES.get(
            mode,
            MEMORY_MODES["normal"]
        )["limit"]

        history = history[-limit:]

        personality = get_user_setting(
            guild_id,
            user_id,
            "personality",
            Config.DEFAULT_PERSONALITY
        )

        instructions = get_user_setting(
            guild_id,
            user_id,
            "instructions",
            ""
        )

        description = None

        if interaction.guild:

            description = get_personality_description(
                guild_id,
                personality
            )

        if description:

            instructions += (
                "\n\nPERSONALITY:\n"
                + description
            )

        response = await brain.generate(

            message=message,

            history=history,

            bot_name=get_user_setting(
                guild_id,
                user_id,
                "bot_name",
                Config.BOT_NAME
            ),

            language=memory.get_language(
                guild_id,
                user_id
            ),

            dialect=get_user_setting(
                guild_id,
                user_id,
                "dialect",
                Config.DEFAULT_DIALECT
            ),

            personality=personality,

            custom_instructions=instructions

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

        chunks = [
            response[i:i + 1900]
            for i in range(0, len(response), 1900)
        ]

        for chunk in chunks:

            await interaction.followup.send(
                chunk
            )

    except Exception as error:

        print(f"[Chat Error] {error}")

        traceback.print_exc()

        await interaction.followup.send(
            "تعذر الاتصال بالذكاء الاصطناعي."
        )


# ==========================================
# SLASH COMMAND: SETUP
# ==========================================

@bot.tree.command(
    name="setup",
    description="Configure Bloomy AI"
)
@app_commands.describe(
    channel="Bloomy AI conversation channel"
)
@app_commands.checks.has_permissions(
    administrator=True
)
async def setup(
    interaction,
    channel: discord.TextChannel
):

    memory.set_bot_channel(
        interaction.guild_id,
        channel.id
    )

    set_guild_setting(
        interaction.guild_id,
        "auto_reply",
        "true"
    )

    embed = discord.Embed(

        title="🌸 Bloomy AI Setup",

        description=(
            f"**Conversation Channel:** {channel.mention}\n\n"
            "**Mention Replies:** Enabled\n"
            "**Automatic Replies:** Enabled\n"
            "**Status:** Configured"
        ),

        color=discord.Color.from_rgb(
            120,
            90,
            255
        )

    )

    await interaction.response.send_message(
        embed=embed,
        ephemeral=True
    )


# ==========================================
# SLASH COMMAND: PERSONALITY
# ==========================================

@bot.tree.command(
    name="personality",
    description="Change Bloomy AI personality"
)
@app_commands.describe(
    name="Personality name"
)
async def personality(interaction, name: str):

    guild_id = interaction.guild_id

    if not guild_id:

        await interaction.response.send_message(
            "استخدم الأمر داخل السيرفر.",
            ephemeral=True
        )

        return

    custom = get_custom_personalities(guild_id)

    available = {
        **DEFAULT_PERSONALITIES,
        **custom
    }

    if name not in available:

        await interaction.response.send_message(
            "الشخصية غير موجودة. استخدم `/personalities`.",
            ephemeral=True
        )

        return

    set_user_setting(
        guild_id,
        interaction.user.id,
        "personality",
        name
    )

    await interaction.response.send_message(
        f"🎭 تم تغيير شخصيتك إلى **{name}**.",
        ephemeral=True
    )


# ==========================================
# LIST PERSONALITIES
# ==========================================

@bot.tree.command(
    name="personalities",
    description="Show available personalities"
)
async def personalities(interaction):

    guild_id = interaction.guild_id

    custom = (
        get_custom_personalities(guild_id)
        if guild_id else {}
    )

    embed = discord.Embed(
        title="🎭 Bloomy AI Personalities",
        color=discord.Color.blurple()
    )

    for name, description in DEFAULT_PERSONALITIES.items():

        embed.add_field(
            name=name,
            value=description,
            inline=True
        )

    if custom:

        embed.add_field(
            name="Custom Personalities",
            value="\n".join(custom.keys())[:1000],
            inline=False
        )

    await interaction.response.send_message(
        embed=embed,
        ephemeral=True
    )


# ==========================================
# CREATE PERSONALITY
# ADMIN ONLY
# ==========================================

@bot.tree.command(
    name="create_personality",
    description="Create a custom personality"
)
@app_commands.describe(
    name="Personality name",
    description="Personality instructions"
)
@app_commands.checks.has_permissions(
    administrator=True
)
async def create_personality(
    interaction,
    name: str,
    description: str
):

    guild_id = interaction.guild_id

    if not guild_id:
        return

    if len(name) > 40 or len(description) > 1500:

        await interaction.response.send_message(
            "الاسم بحد أقصى 40 حرفاً والوصف 1500 حرف.",
            ephemeral=True
        )

        return

    custom = get_custom_personalities(guild_id)

    if name in DEFAULT_PERSONALITIES or name in custom:

        await interaction.response.send_message(
            "هذه الشخصية موجودة مسبقاً.",
            ephemeral=True
        )

        return

    if len(custom) >= 30:

        await interaction.response.send_message(
            "وصلت إلى الحد الأقصى للشخصيات المخصصة.",
            ephemeral=True
        )

        return

    custom[name] = description

    save_custom_personalities(
        guild_id,
        custom
    )

    await interaction.response.send_message(
        f"✅ تم إنشاء شخصية **{name}** بنجاح.",
        ephemeral=True
    )


# ==========================================
# EDIT PERSONALITY
# ADMIN ONLY
# ==========================================

@bot.tree.command(
    name="edit_personality",
    description="Edit a custom personality"
)
@app_commands.describe(
    name="Existing personality name",
    description="New personality instructions"
)
@app_commands.checks.has_permissions(
    administrator=True
)
async def edit_personality(
    interaction,
    name: str,
    description: str
):

    guild_id = interaction.guild_id

    if not guild_id:
        return

    custom = get_custom_personalities(guild_id)

    if name not in custom:

        await interaction.response.send_message(
            "لم يتم العثور على الشخصية المخصصة.",
            ephemeral=True
        )

        return

    if len(description) > 1500:

        await interaction.response.send_message(
            "الوصف طويل جداً.",
            ephemeral=True
        )

        return

    custom[name] = description

    save_custom_personalities(
        guild_id,
        custom
    )

    await interaction.response.send_message(
        f"✅ تم تعديل شخصية **{name}**.",
        ephemeral=True
    )


# ==========================================
# DELETE PERSONALITY
# ADMIN ONLY
# ==========================================

@bot.tree.command(
    name="delete_personality",
    description="Delete a custom personality"
)
@app_commands.describe(
    name="Personality name"
)
@app_commands.checks.has_permissions(
    administrator=True
)
async def delete_personality(
    interaction,
    name: str
):

    guild_id = interaction.guild_id

    if not guild_id:
        return

    custom = get_custom_personalities(guild_id)

    if name not in custom:

        await interaction.response.send_message(
            "الشخصية غير موجودة.",
            ephemeral=True
        )

        return

    del custom[name]

    save_custom_personalities(
        guild_id,
        custom
    )

    await interaction.response.send_message(
        f"🗑️ تم حذف شخصية **{name}**.",
        ephemeral=True
    )


# ==========================================
# MEMORY MODE
# ==========================================

@bot.tree.command(
    name="memory_mode",
    description="Change your memory type"
)
@app_commands.choices(

    mode=[

        app_commands.Choice(
            name="ذاكرة قصيرة",
            value="short"
        ),

        app_commands.Choice(
            name="ذاكرة عادية",
            value="normal"
        ),

        app_commands.Choice(
            name="ذاكرة طويلة",
            value="long"
        ),

        app_commands.Choice(
            name="ذاكرة معقدة احترافية",
            value="professional"
        )

    ]

)
async def memory_mode(
    interaction,
    mode: app_commands.Choice[str]
):

    guild_id = interaction.guild_id or 0

    user_id = interaction.user.id

    set_user_setting(
        guild_id,
        user_id,
        "memory_mode",
        mode.value
    )

    selected = MEMORY_MODES[mode.value]

    await interaction.response.send_message(

        f"🧠 تم تغيير نوع الذاكرة إلى **{selected['name']}**.\n"
        f"حد السياق المطلوب: `{selected['limit']}` رسالة.",

        ephemeral=True

    )


# ==========================================
# CUSTOM INSTRUCTIONS
# ADMIN ONLY
# ==========================================

@bot.tree.command(
    name="server_instructions",
    description="Set server-wide AI instructions"
)
@app_commands.describe(
    instructions="Custom instructions for Bloomy"
)
@app_commands.checks.has_permissions(
    administrator=True
)
async def server_instructions(
    interaction,
    instructions: str
):

    if len(instructions) > 3000:

        await interaction.response.send_message(
            "الحد الأقصى 3000 حرف.",
            ephemeral=True
        )

        return

    set_guild_setting(
        interaction.guild_id,
        "instructions",
        instructions
    )

    await interaction.response.send_message(
        "✍️ تم حفظ تعليمات السيرفر.",
        ephemeral=True
    )


# ==========================================
# RENAME
# ADMIN ONLY
# ==========================================

@bot.tree.command(
    name="rename",
    description="Change your Bloomy AI name"
)
@app_commands.describe(
    name="New AI name"
)
@app_commands.checks.has_permissions(
    administrator=True
)
async def rename(
    interaction,
    name: str
):

    if len(name) > 50:

        await interaction.response.send_message(
            "الاسم طويل جداً.",
            ephemeral=True
        )

        return

    set_guild_setting(
        interaction.guild_id,
        "bot_custom_name",
        name
    )

    await interaction.response.send_message(
        f"🌸 تم تغيير اسم Bloomy في إعدادات السيرفر إلى **{name}**.",
        ephemeral=True
    )


# ==========================================
# CLEAR MEMORY
# ==========================================

@bot.tree.command(
    name="clear",
    description="Clear your conversation memory"
)
async def clear(interaction):

    memory.clear_history(
        interaction.guild_id or 0,
        interaction.user.id
    )

    await interaction.response.send_message(
        "🧠 تم مسح ذاكرتك المحادثية.",
        ephemeral=True
    )


# ==========================================
# PROFILE
# ==========================================

@bot.tree.command(
    name="profile",
    description="View your Bloomy profile"
)
async def profile(interaction):

    guild_id = interaction.guild_id or 0

    user_id = interaction.user.id

    mode = get_user_setting(
        guild_id,
        user_id,
        "memory_mode",
        "normal"
    )

    scope = user_scope(guild_id, user_id)

    embed = discord.Embed(
        title="🌸 Bloomy AI Profile",
        color=discord.Color.blurple()
    )

    embed.add_field(
        name="Language",
        value=memory.get_language(
            guild_id,
            user_id
        )
    )

    embed.add_field(
        name="Personality",
        value=get_user_setting(
            guild_id,
            user_id,
            "personality",
            Config.DEFAULT_PERSONALITY
        )
    )

    embed.add_field(
        name="Dialect",
        value=get_user_setting(
            guild_id,
            user_id,
            "dialect",
            Config.DEFAULT_DIALECT
        )
    )

    embed.add_field(
        name="Memory Mode",
        value=MEMORY_MODES.get(
            mode,
            MEMORY_MODES["normal"]
        )["name"]
    )

    embed.add_field(
        name="Messages",
        value=str(
            memory.get_message_count(
                guild_id,
                user_id
            )
        )
    )

    await interaction.response.send_message(
        embed=embed,
        ephemeral=True
    )


# ==========================================
# PING
# ==========================================

@bot.tree.command(
    name="ping",
    description="Check Bloomy AI latency"
)
async def ping(interaction):

    latency = round(bot.latency * 1000)

    await interaction.response.send_message(
        f"🌸 Bloomy AI Online\nLatency: `{latency}ms`"
    )


# ==========================================
# HELP
# ==========================================

@bot.tree.command(
    name="help",
    description="Show Bloomy AI commands"
)
async def help_command(interaction):

    embed = discord.Embed(
        title="🌸 Bloomy AI Commands",
        color=discord.Color.blurple()
    )

    embed.add_field(
        name="General",
        value=(
            "`/chat`\n"
            "`/profile`\n"
            "`/clear`\n"
            "`/language`\n"
            "`/memory_mode`\n"
            "`/ping`"
        ),
        inline=True
    )

    embed.add_field(
        name="Personalities",
        value=(
            "`/personality`\n"
            "`/personalities`"
        ),
        inline=True
    )

    embed.add_field(
        name="Administration",
        value=(
            "`/setup`\n"
            "`/rename`\n"
            "`/server_instructions`\n"
            "`/create_personality`\n"
            "`/edit_personality`\n"
            "`/delete_personality`"
        ),
        inline=False
    )

    await interaction.response.send_message(
        embed=embed,
        ephemeral=True
    )


# ==========================================
# ERROR HANDLING
# ==========================================

@bot.tree.error
async def global_app_error(interaction, error):

    original = getattr(
        error,
        "original",
        error
    )

    print(
        f"[Slash Command Error] {type(original).__name__}: {original}"
    )

    traceback.print_exception(
        type(original),
        original,
        original.__traceback__
    )

    if isinstance(
        error,
        app_commands.MissingPermissions
    ):

        text = "⛔ هذا الأمر مخصص للإدارة."

    else:

        text = "حدث خطأ أثناء تنفيذ الأمر."

    try:

        if interaction.response.is_done():

            await interaction.followup.send(
                text,
                ephemeral=True
            )

        else:

            await interaction.response.send_message(
                text,
                ephemeral=True
            )

    except discord.HTTPException:

        pass


# ==========================================
# START
# ==========================================

if __name__ == "__main__":

    print("[Bloomy] Starting...")

    bot.run(Config.DISCORD_TOKEN)
