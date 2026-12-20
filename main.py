import asyncio
import io
import json
import logging
import re
import traceback
import random
import time

import discord
from discord import app_commands
from discord.ext import commands

from config import Config
from core.memory import Memory
from core.cloudflare import BloomyBrain, CF_MODEL_CATALOG, catalog_entry
from core.intent import (
    AutoResult, detect_intent, execute_auto_intent, format_search_prompt,
    guard_fake_attachment, parse_llm_intent,
)
from core.reactions import (
    ReactionGate, detect_reaction_request, pick_reaction,
)
from core.server_admin import (
    claims_server_execution, execute_server_action, guard_server_claim,
    parse_server_action,
)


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
BLOOMY_VERSION = "4.0.4"
reaction_gate = ReactionGate(
    chance=Config.REACTION_CHANCE,
    cooldown_seconds=Config.REACTION_COOLDOWN_SECONDS,
)
active_requests = set()
channel_locks = {}
channel_pending = {}


def cooldown_wait(user_id):
    """Seconds this user must wait before another AI request (0 = go)."""
    return brain.cooldown.check_and_record(user_id)


def friendly_ai_error(error):
    if isinstance(error, RuntimeError) and str(error).strip():
        return str(error)
    return "واجهت ضغطاً مؤقتاً وما قدرت أكمل طلبك. جرّب إرساله مرة ثانية بعد قليل."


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
    sent = None
    for index, part in enumerate(chunks):
        sent = await message.reply(
            part,
            mention_author=False,
            view=view if index == len(chunks) - 1 else None,
        )
    return sent


async def build_ai_response(guild_id, user_id, user_message, save_history=True, images=None,
                            web_search=False, analysis_mode=False, personality_override=None):
    language = memory.get_language(guild_id, user_id)
    dialect = get_user_setting(
        guild_id, user_id, "dialect", Config.DEFAULT_DIALECT
    )
    personality = personality_override or get_user_setting(
        guild_id, user_id, "personality", Config.DEFAULT_PERSONALITY
    )
    # Keep the assistant name separate from its personality (Funny, Professional, etc.).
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

    model_override = None
    if guild_id:
        saved_model = get_guild_setting(guild_id, "cf_text_model", "")
        if saved_model and catalog_entry(saved_model):
            model_override = saved_model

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
        model_override=model_override,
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


def recent_history(guild_id, user_id, limit=12):
    personality = get_user_setting(
        guild_id, user_id, "personality", Config.DEFAULT_PERSONALITY
    )
    return memory.get_history(
        guild_id, user_id, limit=limit, personality=personality
    )


def detect_message_intent(text, has_attachment=False, guild_id=0, user_id=0):
    intent = detect_intent(
        text, has_attachment=has_attachment,
        auto_image=Config.AUTO_IMAGE, auto_search=Config.AUTO_SEARCH,
        history=recent_history(guild_id, user_id) if user_id else None,
    )
    logger.info(
        "Intent | kind=%s reason=%s uncertain=%s auto_image=%s "
        "auto_search=%s has_attachment=%s text=%r",
        intent.kind, intent.reason, intent.uncertain,
        Config.AUTO_IMAGE, Config.AUTO_SEARCH, has_attachment,
        str(text)[:120],
    )
    return intent


async def guard_ai_answer(answer, user_text, guild_id, user_id,
                          user_attached_image=False):
    """Intercept hallucinated attachments in outgoing AI text.

    Returns an AutoResult (real image or honest text) or None if clean.
    """
    result = await guard_fake_attachment(
        answer, generate_image=brain.generate_image, user_text=user_text,
        history=recent_history(guild_id, user_id),
        user_attached_image=user_attached_image,
    )
    if result is not None:
        logger.warning(
            "Fake attachment intercepted | generated=%s user_text=%r",
            result.generated, str(user_text)[:120],
        )
        brain.stats["fake_attachments_blocked"] = (
            brain.stats.get("fake_attachments_blocked", 0) + 1
        )
        if result.generated:
            brain.stats["auto_images"] = brain.stats.get("auto_images", 0) + 1
        return result
    # Hallucinated server execution («سويت لك كل شي» with nothing built):
    # never send the lie; honest correction instead. Primary chat paths
    # intercept earlier and offer the real builder confirmation.
    correction = guard_server_claim(answer)
    if correction:
        logger.warning(
            "Fake server-execution claim intercepted | user_text=%r",
            str(user_text)[:120],
        )
        brain.stats["fake_server_claims_blocked"] = (
            brain.stats.get("fake_server_claims_blocked", 0) + 1
        )
        return AutoResult("text", text=correction)
    return None


async def maybe_react(message, user_text, forced_emoji=None):
    """Sentiment/topic reaction on a message Bloomy engages with."""
    if not Config.REACTIONS_ENABLED or message.author.bot:
        return
    emoji = forced_emoji or pick_reaction(user_text)
    if not emoji:
        return
    if not forced_emoji and not reaction_gate.should_react(
            message.author.id, emoji):
        return
    try:
        await message.add_reaction(emoji)
    except discord.HTTPException:
        pass  # missing Add Reactions permission etc.: stay silent



async def add_explicit_reactions(target_message, emojis):
    """Add user-requested reactions; returns how many actually landed.

    Explicit requests («سوي لي رياكشن») bypass the sentiment chance roll
    and cooldown entirely — the user asked, so it happens.
    """
    added = 0
    for emoji in emojis:
        try:
            await target_message.add_reaction(emoji)
            added += 1
        except discord.HTTPException:
            logger.warning("Explicit reaction failed | emoji=%s", emoji)
    if added:
        brain.stats["explicit_reactions"] = (
            brain.stats.get("explicit_reactions", 0) + added
        )
    return added


_REACTION_REPLIES = [
    "تم يا وحش {emojis}",
    "حاضر، خذ {emojis}",
    "أبشر {emojis} كذا تمام؟",
    "سويتها لك {emojis}",
]


def reaction_reply(emojis):
    template = _REACTION_REPLIES[
        brain.stats.get("explicit_reactions", 0) % len(_REACTION_REPLIES)
    ]
    return template.format(emojis="".join(emojis))

async def seed_feedback_reactions(sent_message):
    """👍/👎 on Bloomy's own AI replies so users can rate them."""
    if not Config.FEEDBACK_REACTIONS or sent_message is None:
        return
    for emoji in ("👍", "👎"):
        try:
            await sent_message.add_reaction(emoji)
        except discord.HTTPException:
            return


def save_exchange(guild_id, user_id, user_text, assistant_text):
    personality = get_user_setting(
        guild_id, user_id, "personality", Config.DEFAULT_PERSONALITY
    )
    memory.add_message(guild_id, user_id, "user", user_text, personality=personality)
    memory.add_message(
        guild_id, user_id, "assistant", assistant_text, personality=personality
    )


async def run_auto_intent(intent, original_text, guild_id, user_id):
    """Execute a natural image/search request; None means normal chat."""
    if intent.uncertain and Config.AUTO_INTENT_LLM:
        try:
            raw = await brain.classify_intent(original_text)
            intent = parse_llm_intent(raw, original_text)
        except Exception:
            logger.warning("LLM intent classification failed; normal chat")
            return None
    if not intent.actionable:
        return None
    logger.info("Auto intent: kind=%s reason=%s", intent.kind, intent.reason)

    async def build_answer(prompt, save_history=False):
        # History is saved by the caller with the user's original words,
        # not the synthetic search/fallback prompt.
        return await build_ai_response(
            guild_id, user_id, prompt, save_history=False
        )

    result = await execute_auto_intent(
        intent, original_text,
        generate_image=brain.generate_image,
        fetch_web_results=_fetch_web_results,
        build_answer=build_answer,
    )
    if result.generated:
        brain.stats["auto_images"] = brain.stats.get("auto_images", 0) + 1
    if result.searched:
        brain.stats["auto_searches"] = brain.stats.get("auto_searches", 0) + 1
    return result



async def audit_server_action(guild, requester, action, result):
    logger.info(
        "Server management | guild=%s requester=%s kind=%s status=%s",
        getattr(guild, "id", None), getattr(requester, "id", None),
        action.kind, result.status,
    )
    if guild is None:
        return
    raw_channel = get_guild_setting(guild.id, "audit_channel", "")
    if raw_channel and str(raw_channel).isdigit():
        channel = guild.get_channel(int(raw_channel))
        if channel is not None:
            try:
                await channel.send(
                    f"🛡️ {requester.mention} طلب إدارة سيرفر "
                    f"({action.kind}): {result.message}"[:1900]
                )
            except discord.HTTPException:
                logger.warning("Could not write server audit log")


async def run_server_action(action, guild, requester, current_channel=None,
                            confirmed=False):
    result = await execute_server_action(
        action, guild, requester,
        guild.me if guild else None,
        current_channel=current_channel, confirmed=confirmed,
    )
    if result.status == "ok":
        brain.stats["server_actions"] = brain.stats.get("server_actions", 0) + 1
    await audit_server_action(guild, requester, action, result)
    return result


class ServerConfirmView(discord.ui.View):
    """Confirmation buttons for destructive server actions.

    Only the original requester can click; times out after 60 seconds.
    """

    def __init__(self, action, guild, requester, current_channel, original_text):
        super().__init__(timeout=60)
        self.action = action
        self.guild = guild
        self.requester = requester
        self.current_channel = current_channel
        self.original_text = original_text
        self.message = None
        if action.kind == "build_server":
            self.confirm.label = "✅ تنفيذ الكل"

    async def interaction_check(self, interaction):
        if interaction.user.id != self.requester.id:
            await interaction.response.send_message(
                "التأكيد لصاحب الطلب فقط.", ephemeral=True
            )
            return False
        return True

    @discord.ui.button(label="✅ تنفيذ", style=discord.ButtonStyle.danger)
    async def confirm(self, interaction, button):
        await interaction.response.defer()
        result = await run_server_action(
            self.action, self.guild, self.requester,
            current_channel=self.current_channel, confirmed=True,
        )
        save_exchange(
            self.guild.id, self.requester.id, self.original_text, result.message
        )
        await interaction.edit_original_response(content=result.message, view=None)
        self.stop()

    @discord.ui.button(label="❌ إلغاء", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction, button):
        save_exchange(
            self.guild.id, self.requester.id, self.original_text,
            "تم إلغاء إجراء إدارة السيرفر.",
        )
        await interaction.response.edit_message(
            content="❌ تم الإلغاء، ما نفّذت شي.", view=None
        )
        self.stop()

    async def on_timeout(self):
        if self.message is not None:
            try:
                await self.message.edit(
                    content="⌛ انتهت مهلة التأكيد، ما نفّذت شي.", view=None
                )
            except discord.HTTPException:
                pass


async def offer_real_server_builder(message, user_text):
    """LLM claimed it built the server but nothing ran: correct the lie
    and offer the REAL builder plan with confirmation buttons."""
    guild_id = message.guild.id if message.guild else 0
    correction = guard_server_claim("سويت لك كل شي")  # honest text
    brain.stats["fake_server_claims_blocked"] = (
        brain.stats.get("fake_server_claims_blocked", 0) + 1
    )
    logger.warning(
        "Fake server-execution claim intercepted | user_text=%r",
        str(user_text)[:120],
    )
    if not (message.guild and Config.SERVER_MANAGEMENT):
        await send_channel_reply(message, correction)
        save_exchange(guild_id, message.author.id, user_text, correction)
        return
    action = parse_server_action("اصنع كل شي")
    result = await run_server_action(
        action, message.guild, message.author,
        current_channel=message.channel,
    )
    if result.status == "confirm_needed":
        view = ServerConfirmView(
            action, message.guild, message.author, message.channel, user_text,
        )
        sent = await message.reply(
            correction + "\n\n" + result.message
            + "\nاضغط ✅ تنفيذ الكل أو ❌ إلغاء (عندك 60 ثانية).",
            view=view, mention_author=False,
        )
        view.message = sent
    else:
        text = correction + "\n\n" + result.message
        await send_channel_reply(message, text)
        save_exchange(guild_id, message.author.id, user_text, text)


async def process_ai_message(message, user_message):
    guild_id = message.guild.id if message.guild else 0
    # Explicit reaction request («سوي لي رياكشن»): just do it, no AI
    # cooldown, no chance roll, no LLM saying it cannot.
    requested = detect_reaction_request(user_message)
    if requested:
        if not Config.REACTIONS_ENABLED:
            reply = "الرياكشنات مطفية من إعداداتي الحين 🙏 فعّلها وارجع اطلب."
            await message.reply(reply, mention_author=False)
            save_exchange(guild_id, message.author.id, user_message, reply)
            return
        added = await add_explicit_reactions(message, requested)
        if added:
            reply = reaction_reply(requested[:added])
        else:
            reply = "حاولت والله، بس ما عندي صلاحية رياكشنات في الروم ذا 🙏"
        await message.reply(reply, mention_author=False)
        save_exchange(guild_id, message.author.id, user_message, reply)
        logger.info(
            "Explicit reaction | emojis=%s added=%d", requested, added
        )
        return
    key = (guild_id, message.author.id)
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
    wait = cooldown_wait(message.author.id)
    if wait > 0:
        await message.reply(
            f"هدّي شوي 😄 انتظر {wait:.0f} ثواني قبل الطلب الجاي.",
            mention_author=False,
        )
        return

    channel_pending[channel_id] = pending + 1
    active_requests.add(key)
    loading = None
    lock = channel_locks.setdefault(message.channel.id, asyncio.Lock())
    try:
        emoji = (
            discord.utils.get(message.guild.emojis, name="loading")
            if message.guild else None
        )
        loading = emoji or "⏳"
        try:
            await message.add_reaction(loading)
        except discord.HTTPException:
            loading = None

        images = await collect_image_attachments(message)
        # Serialize generation per channel so bursts of group chat become an orderly queue.
        async with lock:
            # Server management («سو روم اسمه ألعاب») — owner/Administrator
            # only, confirmation for destructive actions.
            server_action = (
                parse_server_action(user_message)
                if Config.SERVER_MANAGEMENT else None
            )
            if server_action is not None:
                async with message.channel.typing():
                    result = await run_server_action(
                        server_action, message.guild, message.author,
                        current_channel=message.channel,
                    )
                if result.status == "confirm_needed":
                    view = ServerConfirmView(
                        server_action, message.guild, message.author,
                        message.channel, user_message,
                    )
                    sent = await message.reply(
                        result.message + "\nاضغط ✅ تنفيذ أو ❌ إلغاء "
                        "(عندك 60 ثانية).",
                        view=view, mention_author=False,
                    )
                    view.message = sent
                else:
                    await send_channel_reply(message, result.message)
                    save_exchange(
                        guild_id, message.author.id, user_message, result.message
                    )
                await maybe_react(
                    message, user_message,
                    forced_emoji="🛡️" if result.status == "ok" else "⚠️",
                )
                return

            # Natural requests first: «سو صورة...» generates via FLUX and
            # «ابحث عن...» / latest-news questions search the web, with no
            # slash command. Detection uses the raw message, not group context.
            intent = detect_message_intent(user_message, has_attachment=bool(images),
                                          guild_id=guild_id, user_id=message.author.id)
            async with message.channel.typing():
                auto_result = await run_auto_intent(
                    intent, user_message, guild_id, message.author.id
                )
            if auto_result is not None:
                if auto_result.kind == "text" and \
                        claims_server_execution(auto_result.text):
                    await offer_real_server_builder(message, user_message)
                    await maybe_react(message, user_message, forced_emoji="⚠️")
                    return
                if auto_result.kind == "text":
                    guarded = await guard_ai_answer(
                        auto_result.text, user_message, guild_id,
                        message.author.id, user_attached_image=bool(images),
                    )
                    if guarded is not None:
                        auto_result = guarded
                if auto_result.kind == "image" and auto_result.image_bytes:
                    file = discord.File(
                        fp=io.BytesIO(auto_result.image_bytes),
                        filename="bloomy_image.png",
                    )
                    sent = await message.reply(
                        auto_result.caption, file=file, mention_author=False
                    )
                    logger.info(
                        "Image sent as attachment | bytes=%d prompt=%r",
                        len(auto_result.image_bytes), intent.prompt[:120],
                    )
                    save_exchange(
                        guild_id, message.author.id, user_message,
                        f"[تم توليد صورة: {intent.prompt or auto_result.caption}]",
                    )
                    reaction = "🎨"
                    await seed_feedback_reactions(sent)
                else:
                    sent = await send_channel_reply(message, auto_result.text)
                    save_exchange(
                        guild_id, message.author.id, user_message,
                        auto_result.text,
                    )
                    reaction = "🔎" if auto_result.searched else "💬"
                    await seed_feedback_reactions(sent)
                await maybe_react(message, user_message, forced_emoji=reaction)
                return

            group_lines = []
            if message.guild:
                active_speakers = set()
                async for prior in message.channel.history(limit=Config.GROUP_CONTEXT_MESSAGES + 1, before=message):
                    if not prior.author.bot and (prior.content.strip() or prior.attachments):
                        body = prior.content[:500] or "[مرفق صورة]"
                        group_lines.append(f"{prior.author.display_name}: {body}")
                        active_speakers.add(prior.author.id)
                group_lines.reverse()
            prompt = user_message or ("حلّل الصورة المرفقة ووصف محتواها." if images else "مرحباً!")
            if group_lines:
                prompt = "سياق المحادثة الجماعية الأخيرة (للفهم فقط):\n" + "\n".join(group_lines) + "\n\nالرسالة الحالية من " + message.author.display_name + ": " + prompt
            async with message.channel.typing():
                answer = await build_ai_response(
                    guild_id, message.author.id, prompt, save_history=False,
                    images=images,
                    analysis_mode=any(x in prompt.lower() for x in ("حلل", "حلّل", "analyze", "analysis")),
                )
                if claims_server_execution(answer):
                    await offer_real_server_builder(message, user_message)
                    await maybe_react(message, user_message, forced_emoji="⚠️")
                    return
                guarded = await guard_ai_answer(
                    answer, user_message, guild_id, message.author.id,
                    user_attached_image=bool(images),
                )
            if guarded is not None and guarded.kind == "image" and guarded.image_bytes:
                file = discord.File(
                    fp=io.BytesIO(guarded.image_bytes),
                    filename="bloomy_image.png",
                )
                sent = await message.reply(
                    guarded.caption, file=file, mention_author=False
                )
                logger.info(
                    "Guard image sent as attachment | bytes=%d",
                    len(guarded.image_bytes),
                )
                save_exchange(
                    guild_id, message.author.id, user_message,
                    f"[تم توليد صورة: {guarded.caption}]",
                )
                await maybe_react(message, user_message, forced_emoji="🎨")
                await seed_feedback_reactions(sent)
                return
            if guarded is not None:
                answer = guarded.text
            save_exchange(guild_id, message.author.id, user_message, answer)
            current_personality = get_user_setting(
                guild_id, message.author.id, "personality", Config.DEFAULT_PERSONALITY
            )
            view = ResponseActions(
                message.author.id, guild_id, user_message,
                personality=current_personality,
            )
            sent = await send_channel_reply(message, answer, view=view)
            await maybe_react(message, user_message)
            await seed_feedback_reactions(sent)
    except Exception as error:
        logger.exception("Message processing failed (%s)", type(error).__name__)
        try:
            await message.reply(friendly_ai_error(error), mention_author=False)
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
            # Don't leak a lock per channel forever.
            lock = channel_locks.get(channel_id)
            if lock is not None and not lock.locked():
                channel_locks.pop(channel_id, None)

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
        wait = cooldown_wait(interaction.user.id)
        if wait > 0:
            await interaction.response.send_message(
                f"انتظر {wait:.0f} ثواني قبل إعادة التوليد.", ephemeral=True
            )
            return
        await interaction.response.defer(thinking=True)
        try:
            answer = await build_ai_response(
                self.guild_id, self.owner_id, self.original_prompt,
                save_history=False, personality_override=self.personality,
            )
            guarded = await guard_ai_answer(
                answer, self.original_prompt, self.guild_id, self.owner_id,
            )
            if guarded is not None and guarded.kind == "image" and guarded.image_bytes:
                file = discord.File(
                    fp=io.BytesIO(guarded.image_bytes),
                    filename="bloomy_image.png",
                )
                await interaction.message.edit(
                    content=guarded.caption, attachments=[file], view=self,
                )
                await interaction.followup.send("تم توليد رد جديد.", ephemeral=True)
                return
            if guarded is not None:
                answer = guarded.text
            chunks = chunk_text(answer)
            await interaction.message.edit(content=chunks[0], view=self)
            for extra in chunks[1:]:
                await interaction.followup.send(extra)
            await interaction.followup.send("تم توليد رد جديد.", ephemeral=True)
        except Exception as error:
            await interaction.followup.send(friendly_ai_error(error), ephemeral=True)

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
        "%s online | version=%s | user_id=%s | servers=%s | model=%s | "
        "auto_image=%s auto_search=%s server_mgmt=%s reactions=%s "
        "feedback=%s image_model=%s",
        Config.BOT_NAME, BLOOMY_VERSION,
        bot.user.id if bot.user else "unknown",
        len(bot.guilds),
        brain.get_model_name(),
        Config.AUTO_IMAGE, Config.AUTO_SEARCH, Config.SERVER_MANAGEMENT,
        Config.REACTIONS_ENABLED, Config.FEEDBACK_REACTIONS,
        Config.CF_IMAGE_MODEL,
    )


@bot.event
async def on_reaction_add(reaction, user):
    """Count 👍/👎 feedback on Bloomy's own messages (ignore seed/bots)."""
    if user.bot or not bot.user:
        return
    if reaction.message.author.id != bot.user.id:
        return
    emoji = str(reaction.emoji)
    if emoji == "👍":
        brain.stats["feedback_positive"] = brain.stats.get("feedback_positive", 0) + 1
    elif emoji == "👎":
        brain.stats["feedback_negative"] = brain.stats.get("feedback_negative", 0) + 1


@bot.event
async def on_message(message):
    if message.author.bot or not bot.user:
        return

    if message.guild:
        mentioned = bot.user in message.mentions
        channel_id = memory.get_bot_channel(message.guild.id)
        auto_reply = str(
            get_guild_setting(message.guild.id, "auto_reply", "true")
        ).lower() == "true"
        if not (mentioned or (channel_id == message.channel.id and auto_reply)):
            return
    # DMs always get a reply, including natural image/search requests.

    user_text = re.sub(rf"<@!?{bot.user.id}>", "", message.content).strip()
    if user_text or message.attachments:
        await process_ai_message(message, user_text)


async def offer_builder_in_chat(interaction, user_text):
    """Correct a hallucinated server build inside /chat + offer builder."""
    guild_id = interaction.guild_id or 0
    correction = guard_server_claim("سويت لك كل شي")
    brain.stats["fake_server_claims_blocked"] = (
        brain.stats.get("fake_server_claims_blocked", 0) + 1
    )
    logger.warning(
        "Fake server-execution claim intercepted (/chat) | user_text=%r",
        str(user_text)[:120],
    )
    if not (interaction.guild and Config.SERVER_MANAGEMENT):
        await interaction.followup.send(correction)
        save_exchange(guild_id, interaction.user.id, user_text, correction)
        return
    action = parse_server_action("اصنع كل شي")
    result = await run_server_action(
        action, interaction.guild, interaction.user,
        current_channel=interaction.channel,
    )
    if result.status == "confirm_needed":
        view = ServerConfirmView(
            action, interaction.guild, interaction.user,
            interaction.channel, user_text,
        )
        sent = await interaction.followup.send(
            correction + "\n\n" + result.message
            + "\nاضغط ✅ تنفيذ الكل أو ❌ إلغاء (عندك 60 ثانية).",
            view=view, wait=True,
        )
        view.message = sent
    else:
        text = correction + "\n\n" + result.message
        await interaction.followup.send(text)
        save_exchange(guild_id, interaction.user.id, user_text, text)


@bot.tree.command(name="chat", description="Talk with Bloomy AI")
@app_commands.describe(message="اكتب رسالتك", image="ارفق صورة اختيارياً لتحليلها")
async def chat(interaction: discord.Interaction, message: str, image: discord.Attachment = None):
    await interaction.response.defer(thinking=True)
    guild_id = interaction.guild_id or 0
    user_id = interaction.user.id
    # «سوي لي رياكشن» inside /chat: no user message exists to react to,
    # so the reactions land on Bloomy's reply.
    requested = detect_reaction_request(message)
    if requested and not image:
        if not Config.REACTIONS_ENABLED:
            await interaction.followup.send(
                "الرياكشنات مطفية من إعداداتي الحين 🙏 فعّلها وارجع اطلب."
            )
            return
        sent = await interaction.followup.send(
            reaction_reply(requested), wait=True
        )
        added = await add_explicit_reactions(sent, requested)
        if not added:
            await interaction.followup.send(
                "حاولت والله، بس ما عندي صلاحية رياكشنات هنا 🙏"
            )
        save_exchange(guild_id, user_id, message, reaction_reply(requested))
        return
    key = (guild_id, user_id)
    if key in active_requests:
        await interaction.followup.send(
            "طلبك السابق لا يزال قيد المعالجة.", ephemeral=True
        )
        return
    wait = cooldown_wait(user_id)
    if wait > 0:
        await interaction.followup.send(
            f"انتظر {wait:.0f} ثواني قبل الطلب الجاي.", ephemeral=True
        )
        return
    active_requests.add(key)
    try:
        images = []
        if image and (image.content_type or "").startswith("image/") and image.size <= Config.MAX_IMAGE_BYTES:
            images.append((await image.read(), image.content_type))
        # Server management works inside /chat too (owner/Administrator).
        server_action = (
            parse_server_action(message) if Config.SERVER_MANAGEMENT else None
        )
        if server_action is not None:
            result = await run_server_action(
                server_action, interaction.guild, interaction.user,
                current_channel=interaction.channel,
            )
            if result.status == "confirm_needed":
                view = ServerConfirmView(
                    server_action, interaction.guild, interaction.user,
                    interaction.channel, message,
                )
                sent = await interaction.followup.send(
                    result.message + "\nاضغط ✅ تنفيذ أو ❌ إلغاء "
                    "(عندك 60 ثانية).",
                    view=view, wait=True,
                )
                view.message = sent
            else:
                await interaction.followup.send(result.message)
                save_exchange(guild_id, user_id, message, result.message)
            return
        # Natural requests work inside /chat too: «سو صورة...» / «ابحث عن...»
        intent = detect_message_intent(message, has_attachment=bool(images),
                                          guild_id=guild_id, user_id=user_id)
        auto_result = await run_auto_intent(intent, message, guild_id, user_id)
        if auto_result is not None:
            if auto_result.kind == "text" and \
                    claims_server_execution(auto_result.text):
                await offer_builder_in_chat(interaction, message)
                return
            if auto_result.kind == "text":
                guarded = await guard_ai_answer(
                    auto_result.text, message, guild_id, user_id,
                    user_attached_image=bool(images),
                )
                if guarded is not None:
                    auto_result = guarded
            if auto_result.kind == "image" and auto_result.image_bytes:
                file = discord.File(
                    fp=io.BytesIO(auto_result.image_bytes),
                    filename="bloomy_image.png",
                )
                sent = await interaction.followup.send(
                    auto_result.caption, file=file, wait=True
                )
                logger.info(
                    "Image sent as attachment (/chat) | bytes=%d prompt=%r",
                    len(auto_result.image_bytes), intent.prompt[:120],
                )
                save_exchange(
                    guild_id, user_id, message,
                    f"[تم توليد صورة: {intent.prompt or auto_result.caption}]",
                )
                await seed_feedback_reactions(sent)
            else:
                sent = None
                for part in chunk_text(auto_result.text):
                    sent = await interaction.followup.send(part, wait=True)
                save_exchange(guild_id, user_id, message, auto_result.text)
                await seed_feedback_reactions(sent)
            return
        answer = await build_ai_response(
            guild_id, user_id, message, images=images, save_history=False
        )
        if claims_server_execution(answer):
            await offer_builder_in_chat(interaction, message)
            return
        guarded = await guard_ai_answer(
            answer, message, guild_id, user_id,
            user_attached_image=bool(images),
        )
        if guarded is not None and guarded.kind == "image" and guarded.image_bytes:
            file = discord.File(
                fp=io.BytesIO(guarded.image_bytes), filename="bloomy_image.png"
            )
            sent = await interaction.followup.send(
                guarded.caption, file=file, wait=True
            )
            save_exchange(
                guild_id, user_id, message,
                f"[تم توليد صورة: {guarded.caption}]",
            )
            await seed_feedback_reactions(sent)
            return
        if guarded is not None:
            answer = guarded.text
        save_exchange(guild_id, user_id, message, answer)
        sent = None
        for part in chunk_text(answer):
            sent = await interaction.followup.send(part, wait=True)
        await seed_feedback_reactions(sent)
    except Exception as error:
        logger.exception("/chat failed: %s", error)
        await interaction.followup.send(friendly_ai_error(error))
    finally:
        active_requests.discard(key)


async def _fetch_web_results(query: str):
    """Fetch a small set of public web search results without blocking Discord's event loop."""
    def _search():
        from ddgs import DDGS
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=4, safesearch="moderate", backend="duckduckgo"))
    return await asyncio.wait_for(asyncio.to_thread(_search), timeout=10)


@bot.tree.command(name="search", description="ابحث في الويب وأجب بمعلومات حديثة")
@app_commands.describe(query="موضوع البحث")
async def search_web(interaction: discord.Interaction, query: str):
    wait = cooldown_wait(interaction.user.id)
    if wait > 0:
        await interaction.response.send_message(
            f"انتظر {wait:.0f} ثواني قبل البحث الجاي.", ephemeral=True
        )
        return
    await interaction.response.defer(thinking=True)
    try:
        results = await _fetch_web_results(query)
        if not results:
            await interaction.followup.send("ما لقيت نتائج مناسبة. جرّب صياغة بحث مختلفة.")
            return
        prompt = format_search_prompt(query, results)
        answer = await build_ai_response(
            interaction.guild_id or 0, interaction.user.id, prompt,
            save_history=False, web_search=False,
        )
        guarded = await guard_ai_answer(
            answer, query, interaction.guild_id or 0, interaction.user.id,
        )
        if guarded is not None and guarded.kind == "image" and guarded.image_bytes:
            file = discord.File(
                fp=io.BytesIO(guarded.image_bytes), filename="bloomy_image.png"
            )
            sent = await interaction.followup.send(
                guarded.caption, file=file, wait=True
            )
            await seed_feedback_reactions(sent)
            return
        if guarded is not None:
            answer = guarded.text
        sent = None
        for part in chunk_text(answer):
            sent = await interaction.followup.send(part, wait=True)
        await seed_feedback_reactions(sent)
    except asyncio.TimeoutError:
        await interaction.followup.send("تأخر محرك البحث. جرّب مرة ثانية بعد قليل.")
    except Exception as exc:
        logger.exception("/search failed (%s)", type(exc).__name__)
        await interaction.followup.send("تعذر البحث حالياً. قد يكون محرك البحث قيّد الطلبات مؤقتاً.")


@bot.tree.command(name="analyze", description="تحليل نص أو صورة أو ملف صورة")
@app_commands.describe(content="النص أو السؤال المطلوب تحليله", image="صورة اختيارية للتحليل")
async def analyze(interaction: discord.Interaction, content: str, image: discord.Attachment = None):
    wait = cooldown_wait(interaction.user.id)
    if wait > 0:
        await interaction.response.send_message(
            f"انتظر {wait:.0f} ثواني قبل التحليل الجاي.", ephemeral=True
        )
        return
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
        guarded = await guard_ai_answer(
            answer, content, interaction.guild_id or 0, interaction.user.id,
            user_attached_image=bool(images),
        )
        if guarded is not None and guarded.kind == "image" and guarded.image_bytes:
            file = discord.File(
                fp=io.BytesIO(guarded.image_bytes), filename="bloomy_image.png"
            )
            sent = await interaction.followup.send(
                guarded.caption, file=file, wait=True
            )
            await seed_feedback_reactions(sent)
            return
        if guarded is not None:
            answer = guarded.text
        sent = None
        for part in chunk_text(answer):
            sent = await interaction.followup.send(part, wait=True)
        await seed_feedback_reactions(sent)
    except Exception as exc:
        logger.warning("/analyze failed: %s", type(exc).__name__)
        await interaction.followup.send(friendly_ai_error(exc))


@bot.tree.command(name="imagine", description="إنشاء صورة من وصف نصي")
@app_commands.describe(prompt="صف الصورة التي تريد إنشاءها")
async def imagine(interaction: discord.Interaction, prompt: str):
    wait = cooldown_wait(interaction.user.id)
    if wait > 0:
        await interaction.response.send_message(
            f"انتظر {wait:.0f} ثواني قبل توليد صورة ثانية.", ephemeral=True
        )
        return
    await interaction.response.defer(thinking=True)
    try:
        image_bytes = await brain.generate_image(prompt)
        file = discord.File(fp=io.BytesIO(image_bytes), filename="bloomy_image.png")
        sent = await interaction.followup.send(
            content=f"🎨 تم! ذي صورتك: {prompt}",
            file=file, wait=True,
        )
        logger.info("Image sent as attachment (/imagine) | bytes=%d",
                    len(image_bytes))
        await seed_feedback_reactions(sent)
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
    for name in BloomyBrain.LANGUAGES.keys()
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
    # Clear across ALL personalities. The previous command only cleared the currently
    # selected personality, which made old conversations appear to survive /clear.
    guild_id = interaction.guild_id or 0
    user_id = interaction.user.id
    memory.clear_all_user_data(guild_id, user_id)
    # Custom user instructions may contain facts that look like remembered information.
    memory.delete_setting(memory.user_scope(guild_id, user_id), "instructions")
    remaining = memory.get_message_count(guild_id, user_id)
    await interaction.response.send_message(
        f"تم مسح سجل محادثاتك وتعليماتك المخصصة في هذا السيرفر عبر جميع الشخصيات. "
        f"إعدادات اللغة واللهجة والشخصية بقيت كما هي. المتبقي: {remaining} رسالة.",
        ephemeral=True,
    )


@bot.tree.command(name="profile", description="عرض إعداداتك")
async def profile(interaction: discord.Interaction):
    guild_id = interaction.guild_id or 0
    user_id = interaction.user.id
    mode = memory.get_memory_mode(guild_id, user_id)
    embed = discord.Embed(
        title="🌸 ملف Bloomy AI",
        color=discord.Color.blurple(),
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
    await interaction.response.send_message(embed=embed, ephemeral=True)


@bot.tree.command(name="ping", description="فحص استجابة Bloomy")
async def ping(interaction: discord.Interaction):
    stats = brain.get_stats()
    last = stats["last_latency"]
    last_text = f" | آخر رد AI: `{last:.1f}s`" if last is not None else ""
    await interaction.response.send_message(
        f"Bloomy متصل. زمن استجابة Discord: `{round(bot.latency * 1000)}ms`{last_text}"
    )


@bot.tree.command(name="model", description="عرض النموذج والمزوّد الحاليين")
async def model_command(interaction: discord.Interaction):
    embed = discord.Embed(
        title="🧠 نموذج Bloomy AI الحالي",
        description=brain.describe_route(),
        color=discord.Color.blurple(),
    )
    await interaction.response.send_message(embed=embed, ephemeral=True)



class ModelSelectView(discord.ui.View):
    """Admin-only runtime switch of the guild's Cloudflare text model."""

    def __init__(self, guild_id, current_model):
        super().__init__(timeout=180)
        self.guild_id = guild_id
        options = []
        for entry in CF_MODEL_CATALOG:
            label = entry["id"].split("/")[-1][:90]
            if entry["paid"]:
                label += " 💳"
            options.append(discord.SelectOption(
                label=label,
                value=entry["id"],
                description=entry["desc"][:100],
                default=(entry["id"] == current_model),
            ))
        select = discord.ui.Select(
            placeholder="اختر نموذج النص لهذا السيرفر (إدارة فقط)",
            options=options[:25],
        )
        select.callback = self.select_callback
        self.add_item(select)
        reset = discord.ui.Button(
            label="رجوع لافتراضي .env", style=discord.ButtonStyle.secondary, row=1
        )
        reset.callback = self.reset_callback
        self.add_item(reset)

    async def select_callback(self, interaction):
        if not await require_admin(interaction):
            return
        selected = interaction.data["values"][0]
        entry = catalog_entry(selected)
        if entry is None:
            await interaction.response.send_message(
                "نموذج غير معروف.", ephemeral=True
            )
            return
        set_guild_setting(self.guild_id, "cf_text_model", selected)
        warning = (
            "\n⚠️ هذا النموذج يحتاج خطة Workers Paid؛ إذا حسابك مجاني "
            "بيرجع البوت تلقائياً للاحتياطي المجاني."
            if entry["paid"] else ""
        )
        await interaction.response.send_message(
            f"تم تبديل نموذج النص في هذا السيرفر إلى `{selected}`.{warning}",
            ephemeral=True,
        )

    async def reset_callback(self, interaction):
        if not await require_admin(interaction):
            return
        set_guild_setting(self.guild_id, "cf_text_model", "")
        await interaction.response.send_message(
            f"رجعنا لافتراضي .env: `{Config.CF_MODEL}`.", ephemeral=True
        )


@bot.tree.command(name="models", description="نماذج Cloudflare المتاحة وتبديل نموذج السيرفر")
async def models_command(interaction: discord.Interaction):
    guild_id = interaction.guild_id or 0
    current = ""
    if guild_id:
        current = get_guild_setting(guild_id, "cf_text_model", "") or ""
    active = current if catalog_entry(current) else Config.CF_MODEL
    free_lines, paid_lines = [], []
    for entry in CF_MODEL_CATALOG:
        mark = "✅ " if entry["id"] == active else "• "
        vision = " 👁️" if entry["vision"] else ""
        line = f"{mark}`{entry['id']}`{vision}\n{entry['desc']}"
        (paid_lines if entry["paid"] else free_lines).append(line)
    embed = discord.Embed(
        title="☁️ نماذج Cloudflare Workers AI",
        description=(
            f"النموذج الحالي لهذا السيرفر: `{active}`\n"
            f"نموذج الصور: `{Config.CF_VISION_MODEL}` 👁️\n"
            f"توليد الصور (/imagine): `{Config.CF_IMAGE_MODEL}`\n\n"
            "**ضمن الحد المجاني (10,000 Neurons يومياً):**\n"
            + "\n".join(free_lines)
            + "\n\n**💳 Workers Paid فقط:**\n"
            + "\n".join(paid_lines)
        )[:4000],
        color=discord.Color.blurple(),
    )
    view = ModelSelectView(guild_id, active) if guild_id else None
    await interaction.response.send_message(embed=embed, view=view, ephemeral=True)


@bot.tree.command(name="stats", description="إحصائيات تشغيل Bloomy")
async def stats_command(interaction: discord.Interaction):
    stats = brain.get_stats()
    uptime = int(stats["uptime_seconds"])
    hours, rem = divmod(uptime, 3600)
    minutes, seconds = divmod(rem, 60)
    last = stats["last_latency"]
    embed = discord.Embed(title="📊 إحصائيات Bloomy AI", color=discord.Color.blurple())
    embed.add_field(name="مدة التشغيل", value=f"{hours}س {minutes}د {seconds}ث")
    embed.add_field(name="طلبات AI", value=str(stats["requests"]))
    embed.add_field(name="نجحت / فشلت", value=f"{stats['successes']} / {stats['failures']}")
    embed.add_field(name="مرات الاحتياطي (fallback)", value=str(stats["fallbacks"]))
    embed.add_field(name="صور مولّدة", value=str(stats.get("images", 0)))
    embed.add_field(name="صور تلقائية (بدون أمر)", value=str(stats.get("auto_images", 0)))
    embed.add_field(name="بحث تلقائي (بدون أمر)", value=str(stats.get("auto_searches", 0)))
    embed.add_field(name="إجراءات إدارة سيرفر", value=str(stats.get("server_actions", 0)))
    embed.add_field(name="رياكشنات بطلب صريح", value=str(stats.get("explicit_reactions", 0)))
    embed.add_field(name="مرفقات مزيفة مُنعت", value=str(stats.get("fake_attachments_blocked", 0)))
    embed.add_field(
        name="تقييم الردود 👍/👎",
        value=f"{stats.get('feedback_positive', 0)} / {stats.get('feedback_negative', 0)}",
    )
    embed.add_field(
        name="آخر نموذج رد",
        value=f"{stats['last_provider'] or '-'} / {stats['last_model'] or '-'}",
    )
    embed.add_field(
        name="زمن آخر رد",
        value=f"{last:.1f} ثانية" if last is not None else "-",
    )
    await interaction.response.send_message(embed=embed, ephemeral=True)


@bot.tree.command(name="help", description="عرض أوامر Bloomy")
async def help_command(interaction: discord.Interaction):
    embed = discord.Embed(
        title="🌸 أوامر Bloomy AI",
        color=discord.Color.blurple(),
        description=(
            "**المحادثة والإعدادات**\n"
            "`/chat` `/search` `/analyze` `/imagine` `/profile` `/clear` `/language` `/dialect` `/memory_mode` `/ping` `/model` `/models` `/stats`\n\n"
            "**الشخصيات**\n"
            "`/personalities` ` /personality`\n\n"
            "**إدارة السيرفر**\n"
            "`/setup` `/rename` `/server_instructions`\n\n"
            "**بدون أوامر، بالكلام الطبيعي**\n"
            "«سو صورة قطة في الفضاء» تولّد صورة، و«ابحث عن سعر الدولار اليوم» "
            "أو «وش آخر أخبار اليوم؟» تبحث في الويب مع المصادر.\n"
            "الأونر/Administrator يقدر يدير السيرفر بالكلام: «سو روم اسمه ألعاب»، "
            "«حط سلو مود 10 ثواني»، «سو رول اسمه VIP لونه ذهبي» — "
            "والحذف يطلب تأكيداً بأزرار.\n\n"
            "استخدم `/personalities` لفتح لوحة الشخصيات التفاعلية."
        ),
    )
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
