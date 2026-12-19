import asyncio
import json
import logging
import re
import traceback

import discord
from discord import app_commands
from discord.ext import commands

from config import Config
from core.memory import Memory
from core.cloudflare import BloomyBrain


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("BloomyAI")

Config.validate()
memory = Memory()
brain = BloomyBrain()

intents = discord.Intents.default()
intents.message_content = True
intents.guilds = True
intents.messages = True

MEMORY_MODES = {
    "short": {"name": "ذاكرة قصيرة", "limit": 30},
    "normal": {"name": "ذاكرة عادية", "limit": 80},
    "long": {"name": "ذاكرة طويلة", "limit": 150},
    "extra_long": {"name": "الذاكرة الأطول", "limit": 220},
}

DEFAULT_PERSONALITIES = BloomyBrain.PERSONALITIES.copy()
active_requests = set()
channel_locks = {}
channel_pending = {}


def guild_scope(guild_id):
    return memory.guild_scope(guild_id)


def user_scope(guild_id, user_id):
    return memory.user_scope(guild_id, user_id)


def get_user_setting(guild_id, user_id, key, default=None):
    return memory.get_setting(user_scope(guild_id, user_id), key, default)


def set_user_setting(guild_id, user_id, key, value):
    memory.set_setting(user_scope(guild_id, user_id), key, value)


def get_guild_setting(guild_id, key, default=None):
    return memory.get_setting(guild_scope(guild_id), key, default)


def set_guild_setting(guild_id, key, value):
    memory.set_setting(guild_scope(guild_id), key, value)


def is_admin(interaction):
    return bool(
        interaction.guild
        and interaction.user.guild_permissions
        and (
            interaction.user.guild_permissions.administrator
            or interaction.user.guild_permissions.manage_guild
        )
    )


async def require_admin(interaction):
    if not is_admin(interaction):
        msg = "⛔ هذا الإجراء مخصص لإدارة السيرفر."
        if interaction.response.is_done():
            await interaction.followup.send(msg, ephemeral=True)
        else:
            await interaction.response.send_message(msg, ephemeral=True)
        return False
    return True


def get_custom_personalities(guild_id):
    raw = get_guild_setting(guild_id, "custom_personalities", "{}")
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def save_custom_personalities(guild_id, data):
    set_guild_setting(
        guild_id,
        "custom_personalities",
        json.dumps(data, ensure_ascii=False),
    )


def get_personality_description(guild_id, name):
    if guild_id:
        custom = get_custom_personalities(guild_id)
        if name in custom:
            return custom[name]
    return DEFAULT_PERSONALITIES.get(name, name)


def chunk_text(text, limit=Config.DISCORD_MESSAGE_LIMIT):
    text = str(text)
    chunks = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(text[:cut])
        text = text[cut:].lstrip()
    if text:
        chunks.append(text)
    return chunks or ["..."]


async def send_channel_reply(message, text, view=None):
    chunks = chunk_text(text)
    for index, part in enumerate(chunks):
        await message.reply(
            part,
            mention_author=False,
            view=view if index == len(chunks) - 1 else None,
        )


async def build_ai_response(guild_id, user_id, user_message, save_history=True, images=None,
                            web_search=False, analysis_mode=False, personality_override=None):
    language = memory.get_language(guild_id, user_id)
    dialect = get_user_setting(
        guild_id, user_id, "dialect", Config.DEFAULT_DIALECT
    )
    personality = personality_override or get_user_setting(
        guild_id, user_id, "personality", Config.DEFAULT_PERSONALITY
    )
    # The bot name is independent from the selected response personality.
    bot_name = get_guild_setting(guild_id, "bot_custom_name", Config.BOT_NAME) if guild_id else Config.BOT_NAME

    instructions = []
    if guild_id:
        server_instructions = get_guild_setting(guild_id, "instructions", "")
        if server_instructions:
            instructions.append("SERVER INSTRUCTIONS:\n" + server_instructions)

    user_instructions = get_user_setting(guild_id, user_id, "instructions", "")
    if user_instructions:
        instructions.append("USER INSTRUCTIONS:\n" + user_instructions)

    description = get_personality_description(guild_id, personality)
    if description:
        instructions.append("PERSONALITY DETAILS:\n" + description)

    mode = memory.get_memory_mode(guild_id, user_id)
    history_limit = MEMORY_MODES.get(mode, MEMORY_MODES["normal"])["limit"]
    history = memory.get_history(guild_id, user_id, limit=history_limit, personality=personality)

    response = await brain.generate(
        message=user_message,
        history=history,
        bot_name=bot_name,
        language=language,
        dialect=dialect,
        personality=personality,
        custom_instructions="\n\n".join(instructions),
        images=images,
        web_search=web_search,
        analysis_mode=analysis_mode,
    )

    if save_history:
        memory.add_message(guild_id, user_id, "user", user_message, personality=personality)
        memory.add_message(guild_id, user_id, "assistant", response, personality=personality)
    return response


async def collect_image_attachments(message):
    images = []
    for attachment in message.attachments[:4]:
        content_type = (attachment.content_type or "").lower()
        if not content_type.startswith("image/"):
            continue
        if attachment.size > Config.MAX_IMAGE_BYTES:
            continue
        if content_type not in ("image/png", "image/jpeg", "image/webp", "image/gif"):
            continue
        try:
            data = await attachment.read()
            images.append((data, content_type))
        except (discord.HTTPException, asyncio.TimeoutError):
            logger.warning("Could not download an image attachment")
    return images


async def process_ai_message(message, user_message):
    key = (message.guild.id, message.author.id)
    channel_id = message.channel.id
    if key in active_requests:
        await message.reply("طلبك السابق لا يزال قيد المعالجة، انتظر دوره.", mention_author=False)
        return
    pending = channel_pending.get(channel_id, 0)
    if pending >= Config.MAX_QUEUED_PER_CHANNEL:
        await message.reply(
            "الروم مزدحم بطلبات الذكاء الاصطناعي حالياً. انتظر قليلاً ثم أعد المحاولة.",
            mention_author=False,
        )
        return

    channel_pending[channel_id] = pending + 1
    active_requests.add(key)
    loading = None
    lock = channel_locks.setdefault(message.channel.id, asyncio.Lock())
    try:
        emoji = discord.utils.get(message.guild.emojis, name="loading")
        loading = emoji or "⏳"
        try:
            await message.add_reaction(loading)
        except discord.HTTPException:
            loading = None

        images = await collect_image_attachments(message)
        # Serialize generation per channel so bursts of group chat become an orderly queue.
        async with lock:
            group_lines = []
            active_speakers = set()
            async for prior in message.channel.history(limit=Config.GROUP_CONTEXT_MESSAGES + 1, before=message):
                if not prior.author.bot and (prior.content.strip() or prior.attachments):
                    body = prior.content[:500] or "[مرفق صورة]"
                    group_lines.append(f"{prior.author.display_name}: {body}")
                    active_speakers.add(prior.author.id)
            active_speakers.add(message.author.id)
            group_lines.reverse()
            prompt = user_message or ("حلّل الصورة المرفقة ووصف محتواها." if images else "مرحباً!")
            if group_lines:
                prompt = "سياق المحادثة الجماعية الأخيرة (للفهم فقط):\n" + "\n".join(group_lines) + "\n\nالرسالة الحالية من " + message.author.display_name + ": " + prompt
            # Automatic chat stays on the configured chat model; web search is a separate provider.
            use_search = False
            async with message.channel.typing():
                answer = await build_ai_response(
                    message.guild.id, message.author.id, prompt,
                    images=images, web_search=use_search,
                    analysis_mode=any(x in prompt.lower() for x in ("حلل", "حلّل", "analyze", "analysis")),
                )
            current_personality = get_user_setting(
                message.guild.id, message.author.id, "personality", Config.DEFAULT_PERSONALITY
            )
            view = ResponseActions(
                message.author.id, message.guild.id, user_message,
                personality=current_personality,
            )
            await send_channel_reply(message, answer, view=view)
            try:
                await message.add_reaction("💬")
            except discord.HTTPException:
                pass
    except Exception as error:
        logger.exception("Message processing failed (%s)", type(error).__name__)
        try:
            await message.reply("واجهت ضغطاً مؤقتاً وما قدرت أكمل طلبك. طلبك ما ضاع، جرّب إرساله مرة ثانية بعد قليل.", mention_author=False)
        except discord.HTTPException:
            pass
    finally:
        if loading is not None:
            try:
                await message.remove_reaction(loading, bot.user)
            except discord.HTTPException:
                pass
        active_requests.discard(key)
        remaining = max(0, channel_pending.get(channel_id, 1) - 1)
        if remaining:
            channel_pending[channel_id] = remaining
        else:
            channel_pending.pop(channel_id, None)


class ResponseActions(discord.ui.View):
    def __init__(self, owner_id, guild_id, original_prompt, personality):
        super().__init__(timeout=600)
        self.owner_id = owner_id
        self.guild_id = guild_id
        self.original_prompt = original_prompt
        self.personality = personality

    async def interaction_check(self, interaction):
        if interaction.user.id != self.owner_id:
            await interaction.response.send_message("الأزرار لصاحب المحادثة فقط.", ephemeral=True)
            return False
        return True

    @discord.ui.button(label="إعادة توليد الرد", style=discord.ButtonStyle.primary, emoji="🔄")
    async def regenerate(self, interaction, button):
        await interaction.response.defer(thinking=True)
        try:
            answer = await build_ai_response(
                self.guild_id, self.owner_id, self.original_prompt,
                save_history=False, personality_override=self.personality,
            )
            await interaction.message.edit(content=answer[:Config.DISCORD_MESSAGE_LIMIT], view=self)
            await interaction.followup.send("تم توليد رد جديد.", ephemeral=True)
        except Exception:
            await interaction.followup.send("تعذر إعادة التوليد حالياً.", ephemeral=True)

    @discord.ui.button(label="شخصياتي", style=discord.ButtonStyle.secondary, emoji="🎭")
    async def edit_personality(self, interaction, button):
        await interaction.response.send_message("افتح `/personalities` لتغيير شخصيتك. الشخصيات المشتركة لا يمكن تعديلها من هذا الزر.", ephemeral=True)


class BloomyBot(commands.Bot):
    async def setup_hook(self):
        synced = await self.tree.sync()
        logger.info("Synced %s application commands", len(synced))

    async def close(self):
        try:
            await brain.close()
        finally:
            memory.close()
            await super().close()


bot = BloomyBot(
    command_prefix=commands.when_mentioned,
    intents=intents,
)


@bot.event
async def on_ready():
    logger.info(
        "%s online | user_id=%s | servers=%s | model=%s",
        Config.BOT_NAME,
        bot.user.id if bot.user else "unknown",
        len(bot.guilds),
        Config.CF_MODEL,
    )


@bot.event
async def on_message(message):
    if message.author.bot or not message.guild or not bot.user:
        return

    mentioned = bot.user in message.mentions
    channel_id = memory.get_bot_channel(message.guild.id)
    auto_reply = str(
        get_guild_setting(message.guild.id, "auto_reply", "true")
    ).lower() == "true"

    if not (mentioned or (channel_id == message.channel.id and auto_reply)):
        return

    user_text = re.sub(rf"<@!?{bot.user.id}>", "", message.content).strip()
    if user_text or message.attachments:
        await process_ai_message(message, user_text)


@bot.tree.command(name="chat", description="Talk with Bloomy AI")
@app_commands.describe(message="اكتب رسالتك", image="ارفق صورة اختيارياً لتحليلها")
async def chat(interaction: discord.Interaction, message: str, image: discord.Attachment = None):
    await interaction.response.defer(thinking=True)
    guild_id = interaction.guild_id or 0
    user_id = interaction.user.id
    key = (guild_id, user_id)
    if key in active_requests:
        await interaction.followup.send(
            "طلبك السابق لا يزال قيد المعالجة.", ephemeral=True
        )
        return
    active_requests.add(key)
    try:
        images = []
        if image and (image.content_type or "").startswith("image/") and image.size <= Config.MAX_IMAGE_BYTES:
            images.append((await image.read(), image.content_type))
        answer = await build_ai_response(guild_id, user_id, message, images=images)
        for part in chunk_text(answer):
            await interaction.followup.send(part)
    except Exception as error:
        logger.exception("/chat failed: %s", error)
        await interaction.followup.send(
            "تعذر الاتصال بخدمة الذكاء الاصطناعي حالياً."
        )
    finally:
        active_requests.discard(key)


@bot.tree.command(name="search", description="ابحث في الويب وأجب بمعلومات حديثة")
@app_commands.describe(query="موضوع البحث")
async def search_web(interaction: discord.Interaction, query: str):
    await interaction.response.defer(thinking=True)
    try:
        answer = await build_ai_response(interaction.guild_id or 0, interaction.user.id,
                                         "ابحث بالويب عن الموضوع التالي، لخص النتائج وميّز الحقائق عن عدم اليقين، واذكر المصادر والروابط التي توفرها أداة البحث: " + query,
                                         save_history=False, web_search=True)
        for part in chunk_text(answer):
            await interaction.followup.send(part)
    except Exception as exc:
        logger.warning("/search failed: %s", type(exc).__name__)
        await interaction.followup.send("البحث غير متاح حالياً. جرّب بعد قليل.")


@bot.tree.command(name="analyze", description="تحليل نص أو صورة أو ملف صورة")
@app_commands.describe(content="النص أو السؤال المطلوب تحليله", image="صورة اختيارية للتحليل")
async def analyze(interaction: discord.Interaction, content: str, image: discord.Attachment = None):
    await interaction.response.defer(thinking=True)
    try:
        images = []
        if image:
            if not (image.content_type or "").startswith("image/") or image.size > Config.MAX_IMAGE_BYTES:
                await interaction.followup.send("ارفق صورة PNG أو JPG أو WEBP بحجم لا يتجاوز 8MB.", ephemeral=True)
                return
            images.append((await image.read(), image.content_type))
        answer = await build_ai_response(interaction.guild_id or 0, interaction.user.id,
                                         "حلّل بدقة واذكر الملاحظات والاستنتاجات والقيود: " + content,
                                         save_history=False, images=images, analysis_mode=True)
        for part in chunk_text(answer):
            await interaction.followup.send(part)
    except Exception as exc:
        logger.warning("/analyze failed: %s", type(exc).__name__)
        await interaction.followup.send("تعذّر إكمال التحليل حالياً. حاول مرة ثانية بعد قليل.")


@bot.tree.command(name="imagine", description="إنشاء صورة من وصف نصي")
@app_commands.describe(prompt="صف الصورة التي تريد إنشاءها")
async def imagine(interaction: discord.Interaction, prompt: str):
    await interaction.response.defer(thinking=True)
    try:
        image_bytes = await brain.generate_image(prompt)
        file = discord.File(fp=__import__("io").BytesIO(image_bytes), filename="bloomy_image.png")
        await interaction.followup.send(content="تم إنشاء الصورة:", file=file)
    except Exception as exc:
        logger.warning("/imagine failed: %s", type(exc).__name__)
        await interaction.followup.send(str(exc) if isinstance(exc, RuntimeError) else "تعذّر إنشاء الصورة حالياً.")


@bot.tree.command(name="setup", description="تحديد روم المحادثة التلقائية")
@app_commands.checks.has_permissions(manage_guild=True)
@app_commands.describe(channel="الروم الذي يرد فيه Bloomy تلقائياً")
async def setup(interaction: discord.Interaction, channel: discord.TextChannel):
    memory.set_bot_channel(interaction.guild_id, channel.id)
    set_guild_setting(interaction.guild_id, "auto_reply", "true")
    embed = discord.Embed(
        title="🌸 تم إعداد Bloomy AI",
        description=(
            f"روم المحادثة: {channel.mention}\n"
            "الرد على المنشن: مفعّل\n"
            "الرد التلقائي في الروم المحدد: مفعّل"
        ),
        color=discord.Color.blurple(),
    )
    await interaction.response.send_message(embed=embed, ephemeral=True)


class PersonalityCreateModal(discord.ui.Modal, title="إنشاء شخصية جديدة"):
    name = discord.ui.TextInput(
        label="اسم الشخصية", max_length=40, placeholder="مثلاً: الباحث"
    )
    description = discord.ui.TextInput(
        label="وصف الشخصية وتعليماتها",
        style=discord.TextStyle.paragraph,
        max_length=1500,
        placeholder="كيف تتحدث؟ ما أسلوبها؟ ما الذي يميزها؟",
    )

    async def on_submit(self, interaction: discord.Interaction):
        if not await require_admin(interaction):
            return
        guild_id = interaction.guild_id
        name = str(self.name).strip()
        description = str(self.description).strip()
        if not name or not description:
            await interaction.response.send_message(
                "الاسم والوصف مطلوبان.", ephemeral=True
            )
            return
        custom = get_custom_personalities(guild_id)
        if name in DEFAULT_PERSONALITIES or name in custom:
            await interaction.response.send_message(
                "هذا الاسم مستخدم مسبقاً.", ephemeral=True
            )
            return
        if len(custom) >= 30:
            await interaction.response.send_message(
                "وصلت للحد الأقصى: 30 شخصية مخصصة.", ephemeral=True
            )
            return
        custom[name] = description
        save_custom_personalities(guild_id, custom)
        await interaction.response.send_message(
            f"تم إنشاء شخصية **{discord.utils.escape_markdown(name)}**.",
            ephemeral=True,
        )


class PersonalityEditModal(discord.ui.Modal, title="تعديل الشخصية"):
    description = discord.ui.TextInput(
        label="الوصف الجديد",
        style=discord.TextStyle.paragraph,
        max_length=1500,
    )

    def __init__(self, guild_id, personality_name, old_description):
        super().__init__()
        self.guild_id = guild_id
        self.personality_name = personality_name
        self.description.default = old_description[:1500]

    async def on_submit(self, interaction: discord.Interaction):
        if not await require_admin(interaction):
            return
        custom = get_custom_personalities(self.guild_id)
        if self.personality_name not in custom:
            await interaction.response.send_message(
                "الشخصية لم تعد موجودة.", ephemeral=True
            )
            return
        custom[self.personality_name] = str(self.description).strip()
        save_custom_personalities(self.guild_id, custom)
        await interaction.response.send_message(
            f"تم تعديل شخصية **{self.personality_name}**.", ephemeral=True
        )


class PersonalityPanel(discord.ui.View):
    def __init__(self, owner_id, guild_id, page=0):
        super().__init__(timeout=180)
        self.owner_id = owner_id
        self.guild_id = guild_id
        self.page = page
        self.refresh_items()

    def get_items(self):
        combined = list(DEFAULT_PERSONALITIES.items())
        combined.extend(get_custom_personalities(self.guild_id).items())
        return combined

    def refresh_items(self):
        self.clear_items()
        items = self.get_items()
        pages = max(1, (len(items) + 24) // 25)
        self.page = max(0, min(self.page, pages - 1))
        start = self.page * 25
        page_items = items[start:start + 25]

        options = [
            discord.SelectOption(
                label=name[:100],
                value=name[:100],
                description=str(description).replace("\n", " ")[:100] or "بدون وصف",
            )
            for name, description in page_items
        ]
        if options:
            select = discord.ui.Select(
                placeholder="اختر شخصية لتفعيلها",
                min_values=1,
                max_values=1,
                options=options,
                custom_id=f"bloomy_personality_select_{self.owner_id}_{self.page}",
            )
            select.callback = self.select_callback
            self.add_item(select)

        previous = discord.ui.Button(
            label="السابق", style=discord.ButtonStyle.secondary,
            disabled=self.page == 0, row=1
        )
        previous.callback = self.previous_callback
        self.add_item(previous)

        next_button = discord.ui.Button(
            label="التالي", style=discord.ButtonStyle.secondary,
            disabled=self.page >= pages - 1, row=1
        )
        next_button.callback = self.next_callback
        self.add_item(next_button)

        create = discord.ui.Button(
            label="إنشاء شخصية", style=discord.ButtonStyle.success, row=2
        )
        create.callback = self.create_callback
        self.add_item(create)

        edit = discord.ui.Button(
            label="تعديل شخصية مخصصة", style=discord.ButtonStyle.primary, row=2
        )
        edit.callback = self.edit_callback
        self.add_item(edit)

        delete = discord.ui.Button(
            label="حذف شخصية مخصصة", style=discord.ButtonStyle.danger, row=2
        )
        delete.callback = self.delete_callback
        self.add_item(delete)

    async def interaction_check(self, interaction):
        if interaction.user.id != self.owner_id:
            await interaction.response.send_message(
                "هذه اللوحة ليست مخصصة لك.", ephemeral=True
            )
            return False
        return True

    async def select_callback(self, interaction):
        name = interaction.data["values"][0]
        all_names = dict(self.get_items())
        if name not in all_names:
            await interaction.response.send_message(
                "الشخصية لم تعد متاحة.", ephemeral=True
            )
            return
        set_user_setting(
            self.guild_id, interaction.user.id, "personality", name
        )
        await interaction.response.send_message(
            f"تم تفعيل شخصية **{discord.utils.escape_markdown(name)}** لك.",
            ephemeral=True,
        )

    async def previous_callback(self, interaction):
        self.page -= 1
        self.refresh_items()
        await interaction.response.edit_message(view=self)

    async def next_callback(self, interaction):
        self.page += 1
        self.refresh_items()
        await interaction.response.edit_message(view=self)

    async def create_callback(self, interaction):
        if not await require_admin(interaction):
            return
        await interaction.response.send_modal(PersonalityCreateModal())

    async def edit_callback(self, interaction):
        if not await require_admin(interaction):
            return
        custom = get_custom_personalities(self.guild_id)
        if not custom:
            await interaction.response.send_message(
                "ما فيه شخصيات مخصصة لتعديلها.", ephemeral=True
            )
            return
        options = [
            discord.SelectOption(label=n[:100], value=n[:100])
            for n in list(custom.keys())[:25]
        ]
        select = discord.ui.Select(
            placeholder="اختر الشخصية التي تريد تعديلها",
            options=options,
        )

        async def callback(select_interaction):
            selected = select.values[0]
            await select_interaction.response.send_modal(
                PersonalityEditModal(
                    self.guild_id, selected, custom[selected]
                )
            )
        select.callback = callback
        view = discord.ui.View(timeout=90)
        view.add_item(select)
        await interaction.response.send_message(
            "اختر الشخصية:", view=view, ephemeral=True
        )

    async def delete_callback(self, interaction):
        if not await require_admin(interaction):
            return
        custom = get_custom_personalities(self.guild_id)
        if not custom:
            await interaction.response.send_message(
                "ما فيه شخصيات مخصصة لحذفها.", ephemeral=True
            )
            return
        options = [
            discord.SelectOption(label=n[:100], value=n[:100])
            for n in list(custom.keys())[:25]
        ]
        select = discord.ui.Select(
            placeholder="اختر الشخصية التي تريد حذفها",
            options=options,
        )

        async def callback(select_interaction):
            selected = select.values[0]
            latest = get_custom_personalities(self.guild_id)
            if selected not in latest:
                await select_interaction.response.send_message(
                    "الشخصية غير موجودة.", ephemeral=True
                )
                return
            del latest[selected]
            save_custom_personalities(self.guild_id, latest)
            await select_interaction.response.send_message(
                f"تم حذف شخصية **{selected}**.", ephemeral=True
            )
        select.callback = callback
        view = discord.ui.View(timeout=90)
        view.add_item(select)
        await interaction.response.send_message(
            "اختر الشخصية:", view=view, ephemeral=True
        )


@bot.tree.command(name="personalities", description="فتح لوحة الشخصيات التفاعلية")
async def personalities(interaction: discord.Interaction):
    if not interaction.guild_id:
        await interaction.response.send_message(
            "استخدم الأمر داخل السيرفر.", ephemeral=True
        )
        return
    panel = PersonalityPanel(
        interaction.user.id, interaction.guild_id
    )
    embed = discord.Embed(
        title="🎭 لوحة شخصيات Bloomy AI",
        description=(
            "اختر شخصية لتفعيلها على حسابك.\n"
            "إنشاء وتعديل وحذف الشخصيات المخصصة متاح لإدارة السيرفر فقط."
        ),
        color=discord.Color.blurple(),
    )
    await interaction.response.send_message(
        embed=embed, view=panel, ephemeral=True
    )


@bot.tree.command(name="personality", description="تغيير شخصيتك")
@app_commands.describe(name="اسم الشخصية")
async def personality(interaction: discord.Interaction, name: str):
    if not interaction.guild_id:
        await interaction.response.send_message(
            "استخدم الأمر داخل السيرفر.", ephemeral=True
        )
        return
    available = dict(DEFAULT_PERSONALITIES)
    available.update(get_custom_personalities(interaction.guild_id))
    if name not in available:
        await interaction.response.send_message(
            "الشخصية غير موجودة. استخدم `/personalities`.", ephemeral=True
        )
        return
    set_user_setting(
        interaction.guild_id, interaction.user.id, "personality", name
    )
    await interaction.response.send_message(
        f"تم تغيير شخصيتك إلى **{name}**.", ephemeral=True
    )


@bot.tree.command(name="memory_mode", description="تغيير نوع الذاكرة")
@app_commands.choices(mode=[
    app_commands.Choice(name="ذاكرة قصيرة (30)", value="short"),
    app_commands.Choice(name="ذاكرة عادية (80)", value="normal"),
    app_commands.Choice(name="ذاكرة طويلة (150)", value="long"),
    app_commands.Choice(name="الذاكرة الأطول (220)", value="extra_long"),
])
async def memory_mode(interaction: discord.Interaction, mode: app_commands.Choice[str]):
    guild_id = interaction.guild_id or 0
    memory.set_memory_mode(guild_id, interaction.user.id, mode.value)
    selected = MEMORY_MODES[mode.value]
    await interaction.response.send_message(
        f"تم اختيار **{selected['name']}**. "
        f"يُحفظ حتى {selected['limit']} رسالة، مع تحديد حجم السياق المرسل للنموذج.",
        ephemeral=True,
    )


@bot.tree.command(name="language", description="تغيير لغة ردود Bloomy")
@app_commands.choices(language=[
    app_commands.Choice(name=name, value=name)
    for name in list(BloomyBrain.LANGUAGES.keys())[:25]
])
async def language(interaction: discord.Interaction, language: app_commands.Choice[str]):
    guild_id = interaction.guild_id or 0
    memory.set_language(guild_id, interaction.user.id, language.value)
    await interaction.response.send_message(
        f"تم تغيير لغة الرد إلى **{language.value}**.", ephemeral=True
    )


@bot.tree.command(name="dialect", description="تغيير اللهجة")
@app_commands.choices(dialect=[
    app_commands.Choice(name=name, value=name)
    for name in BloomyBrain.DIALECTS.keys()
])
async def dialect(interaction: discord.Interaction, dialect: app_commands.Choice[str]):
    guild_id = interaction.guild_id or 0
    set_user_setting(guild_id, interaction.user.id, "dialect", dialect.value)
    await interaction.response.send_message(
        f"تم تغيير اللهجة إلى **{dialect.value}**.", ephemeral=True
    )


@bot.tree.command(name="server_instructions", description="تحديد تعليمات خاصة بالسيرفر")
@app_commands.checks.has_permissions(manage_guild=True)
@app_commands.describe(instructions="التعليمات التي يلتزم بها Bloomy في هذا السيرفر")
async def server_instructions(interaction: discord.Interaction, instructions: str):
    if len(instructions) > 3000:
        await interaction.response.send_message(
            "الحد الأقصى 3000 حرف.", ephemeral=True
        )
        return
    set_guild_setting(interaction.guild_id, "instructions", instructions)
    await interaction.response.send_message(
        "تم حفظ تعليمات السيرفر وستُضاف إلى طلبات الذكاء الاصطناعي.",
        ephemeral=True,
    )


@bot.tree.command(name="rename", description="تغيير اسم Bloomy داخل السيرفر")
@app_commands.checks.has_permissions(manage_guild=True)
@app_commands.describe(name="الاسم الجديد")
async def rename(interaction: discord.Interaction, name: str):
    name = name.strip()
    if not name or len(name) > 50:
        await interaction.response.send_message(
            "الاسم مطلوب وبحد أقصى 50 حرفاً.", ephemeral=True
        )
        return
    set_guild_setting(interaction.guild_id, "bot_custom_name", name)
    await interaction.response.send_message(
        f"تم تغيير اسم المساعد داخل تعليماته إلى **{name}**.",
        ephemeral=True,
    )


@bot.tree.command(name="clear", description="مسح ذاكرتك المحادثية")
async def clear(interaction: discord.Interaction):
    current_personality = get_user_setting(interaction.guild_id or 0, interaction.user.id, "personality", Config.DEFAULT_PERSONALITY)
    memory.clear_history(interaction.guild_id or 0, interaction.user.id, personality=current_personality)
    await interaction.response.send_message(
        "تم مسح سجل محادثاتك المحفوظ.", ephemeral=True
    )


@bot.tree.command(name="profile", description="عرض إعداداتك")
async def profile(interaction: discord.Interaction):
    guild_id = interaction.guild_id or 0
    user_id = interaction.user.id
    mode = memory.get_memory_mode(guild_id, user_id)
    embed = discord.Embed(
        title="🌸 ملف Bloomy AI",
        description="إعداداتك الشخصية في هذا السيرفر.",
        color=discord.Color.from_rgb(153, 102, 255),
    )
    embed.add_field(
        name="اللغة", value=memory.get_language(guild_id, user_id)
    )
    embed.add_field(
        name="اللهجة",
        value=get_user_setting(guild_id, user_id, "dialect", Config.DEFAULT_DIALECT),
    )
    embed.add_field(
        name="الشخصية",
        value=get_user_setting(guild_id, user_id, "personality", Config.DEFAULT_PERSONALITY),
    )
    embed.add_field(
        name="الذاكرة", value=MEMORY_MODES[mode]["name"]
    )
    embed.add_field(
        name="الرسائل المحفوظة",
        value=str(memory.get_message_count(
            guild_id, user_id,
            personality=get_user_setting(guild_id, user_id, "personality", Config.DEFAULT_PERSONALITY),
        )),
    )
    embed.set_footer(text="تُطبّق إعداداتك على محادثاتك القادمة.")
    await interaction.response.send_message(embed=embed, ephemeral=True)


@bot.tree.command(name="ping", description="فحص استجابة Bloomy")
async def ping(interaction: discord.Interaction):
    await interaction.response.send_message(
        f"Bloomy متصل. زمن استجابة Discord: `{round(bot.latency * 1000)}ms`"
    )


@bot.tree.command(name="help", description="عرض دليل أوامر Bloomy")
async def help_command(interaction: discord.Interaction):
    embed = discord.Embed(
        title="🌸 Bloomy AI | مركز المساعدة",
        description=(
            "مساعد متعدد اللغات مع ذاكرة وشخصيات وتحليل صور.\n"
            "اللغة الافتراضية **تلقائية**: يرد بنفس لغة رسالتك."
        ),
        color=discord.Color.from_rgb(153, 102, 255),
    )
    embed.add_field(
        name="💬 المحادثة",
        value="`/chat` محادثة مباشرة\n`/analyze` تحليل نص أو صورة\n`/translate` ترجمة\n`/summarize` تلخيص",
        inline=False,
    )
    embed.add_field(
        name="⚙️ التخصيص",
        value="`/personalities` الشخصيات\n`/language` اللغة\n`/dialect` اللهجة\n`/memory_mode` حجم الذاكرة\n`/profile` ملفك\n`/clear` مسح الذاكرة",
        inline=False,
    )
    embed.add_field(
        name="🛠️ الإدارة والتشخيص",
        value="`/setup` إعداد روم البوت\n`/server_instructions` تعليمات السيرفر\n`/rename` تغيير الاسم\n`/status` حالة الخدمة\n`/ping` سرعة Discord",
        inline=False,
    )
    embed.set_footer(text=f"Bloomy AI • {Config.CF_MODEL}")
    await interaction.response.send_message(embed=embed, ephemeral=True)


@bot.tree.command(name="translate", description="ترجمة نص إلى اللغة التي تحددها")
@app_commands.describe(text="النص المراد ترجمته", target_language="اللغة المطلوبة")
async def translate(interaction: discord.Interaction, text: str, target_language: str):
    await interaction.response.defer(thinking=True)
    if len(text) > 5000 or len(target_language) > 60:
        await interaction.followup.send("النص طويل جداً أو اسم اللغة غير صالح.", ephemeral=True)
        return
    prompt = (
        f"ترجم النص التالي إلى {target_language}. حافظ على المعنى والنبرة والتنسيق. "
        "لا تضف شرحاً أو مقدمة، وإذا كان النص أصلاً باللغة المطلوبة فأخبرني باختصار.\n\n"
        f"{text}"
    )
    try:
        answer = await build_ai_response(
            interaction.guild_id or 0, interaction.user.id, prompt,
            save_history=False, personality_override="Professional"
        )
        for part in chunk_text(answer):
            await interaction.followup.send(part)
    except Exception:
        logger.exception("/translate failed")
        await interaction.followup.send("تعذرت الترجمة حالياً.")


@bot.tree.command(name="summarize", description="تلخيص نص طويل بوضوح")
@app_commands.describe(text="النص المراد تلخيصه", style="شكل التلخيص")
@app_commands.choices(style=[
    app_commands.Choice(name="مختصر", value="مختصر في نقاط"),
    app_commands.Choice(name="مفصل", value="مفصل مع أهم التفاصيل"),
    app_commands.Choice(name="نقاط رئيسية", value="نقاط رئيسية فقط"),
])
async def summarize(interaction: discord.Interaction, text: str,
                    style: str = "مختصر في نقاط"):
    await interaction.response.defer(thinking=True)
    if len(text) > 5000:
        await interaction.followup.send("النص يتجاوز الحد المسموح وهو 5000 حرف.", ephemeral=True)
        return
    style_text = style or "واضح ومتوازن"
    prompt = (
        f"لخّص النص التالي بأسلوب {style_text}. حافظ على الحقائق والأرقام والأسماء، "
        "ولا تضف معلومات غير موجودة في النص.\n\n" + text
    )
    try:
        answer = await build_ai_response(
            interaction.guild_id or 0, interaction.user.id, prompt,
            save_history=False, personality_override="Analyst"
        )
        for part in chunk_text(answer):
            await interaction.followup.send(part)
    except Exception:
        logger.exception("/summarize failed")
        await interaction.followup.send("تعذر تلخيص النص حالياً.")


@bot.tree.command(name="status", description="فحص حالة Bloomy وخدمة الذكاء الاصطناعي")
async def status(interaction: discord.Interaction):
    embed = discord.Embed(
        title="🌸 Bloomy AI | حالة النظام",
        color=discord.Color.green(),
        description="البوت متصل بـ Discord. هذا الفحص لا يرسل طلباً مدفوعاً إلى الموديل.",
    )
    embed.add_field(name="Discord Gateway", value=f"متصل • {round(bot.latency * 1000)}ms", inline=True)
    embed.add_field(name="الموديل", value=f"`{Config.CF_MODEL}`", inline=False)
    embed.add_field(name="الذاكرة", value="SQLite • مفعّلة", inline=True)
    embed.add_field(name="اللغات", value="كشف تلقائي + لغات متعددة", inline=True)
    await interaction.response.send_message(embed=embed, ephemeral=True)


@bot.tree.error
async def on_app_command_error(interaction, error):
    original = getattr(error, "original", error)
    logger.error(
        "Application command error: %s",
        original,
        exc_info=(type(original), original, original.__traceback__),
    )
    if isinstance(error, app_commands.MissingPermissions):
        message = "⛔ تحتاج صلاحية إدارة السيرفر لتنفيذ هذا الأمر."
    else:
        message = "حدث خطأ أثناء تنفيذ الأمر."
    try:
        if interaction.response.is_done():
            await interaction.followup.send(message, ephemeral=True)
        else:
            await interaction.response.send_message(message, ephemeral=True)
    except discord.HTTPException:
        pass


if __name__ == "__main__":
    logger.info("Starting Bloomy AI...")
    bot.run(Config.DISCORD_TOKEN, log_handler=None)
