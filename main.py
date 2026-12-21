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
from core.cloudflare import (
    BloomyBrain, CF_MODEL_CATALOG, GOOGLE_MODEL_CATALOG, MODEL_CATALOG,
    OPENAI_MODEL_CATALOG, catalog_entry, model_pages,
)
from core import filesend
from core.intent import (
    AutoResult, detect_intent, execute_auto_intent, format_search_prompt,
    guard_fake_attachment, parse_llm_intent,
)
from core.reactions import (
    ReactionGate, detect_reaction_request, pick_reaction,
)
from core import features as feat
from core import ui as bui
from core import music as music_mod
from core.parallel import InflightTracker, format_group_prompt
from core.server_admin import (
    claims_server_execution, detect_server_info_request,
    execute_server_action, format_server_info, guard_server_claim,
    parse_server_action, parse_text_confirmation, server_context_block,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("BloomyAI")

Config.validate()
memory = Memory()
brain = BloomyBrain()
store = feat.FeatureStore()
owner_last_active = {}

intents = discord.Intents.default()
intents.message_content = True
intents.guilds = True
intents.messages = True
intents.members = True
intents.voice_states = True  # 5.1 voice music  # welcome/autorole (enable Server Members intent in dev portal)

MEMORY_MODES = {
    "short": {"name": "ذاكرة قصيرة", "limit": 30},
    "normal": {"name": "ذاكرة عادية", "limit": 80},
    "long": {"name": "ذاكرة طويلة", "limit": 150},
    "extra_long": {"name": "الذاكرة الأطول", "limit": 220},
}

DEFAULT_PERSONALITIES = BloomyBrain.PERSONALITIES.copy()
BLOOMY_VERSION = "5.4"
reaction_gate = ReactionGate(
    chance=Config.REACTION_CHANCE,
    cooldown_seconds=Config.REACTION_COOLDOWN_SECONDS,
)
# 5.2 parallel group chat: NO queue, no per-channel lock. Every member
# message runs as its own task and is answered concurrently; replies are
# message-references so answers never mix. Only fairness limits remain:
# a short per-user anti-spam cooldown + per-user in-flight cap here, and
# the brain's high global concurrency cap.
chat_tasks = set()


class GuardedView(discord.ui.View):
    """5.4 crash guard: a failing button/select logs + apologizes,
    it never takes the process down («بعض الاوامر تكرش البوت»)."""

    async def on_error(self, interaction, error, item):
        logger.exception("View error | view=%s item=%s",
                         type(self).__name__, getattr(item, "label", item),
                         exc_info=error)
        try:
            if interaction.response.is_done():
                await interaction.followup.send(
                    "صار خطأ بسيط هنا، ما طاح البوت 🙏 جرّب ثاني.",
                    ephemeral=True)
            else:
                await interaction.response.send_message(
                    "صار خطأ بسيط هنا، ما طاح البوت 🙏 جرّب ثاني.",
                    ephemeral=True)
        except Exception:
            pass


def _log_task_exception(task):
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error("Background task failed (bot stays up)",
                     exc_info=exc)

user_inflight = InflightTracker(Config.MAX_INFLIGHT_PER_USER)
# Pending ✅/❌ confirmations keyed (guild_id, channel_id, user_id) so a
# typed «نفذ»/«نعم» works even if the button is missed.
pending_confirmations = {}
# 5.3: last code/content per user so «عطني الملف» sends a real file.
last_file_content = {}
CONFIRM_TIMEOUT_SECONDS = 600  # 10 minutes, was 60 (button vanished)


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
        guild_obj = bot.get_guild(guild_id) if "bot" in globals() else None
        context = server_context_block(guild_obj)
        if context:
            instructions.append(context)
        server_instructions = get_guild_setting(guild_id, "instructions", "")
        if server_instructions:
            instructions.append("SERVER INSTRUCTIONS:\n" + server_instructions)

    if Config.FACTS_ENABLED:
        block = feat.facts_prompt_block(store.facts(guild_id, user_id))
        if block:
            instructions.append(block)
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

    notice = brain.pop_fallback_notice()
    if notice:
        response = notice + response
    _lang, _code = filesend.extract_code(response)
    if _code.strip():
        last_file_content[(guild_id, user_id)] = (
            _code, filesend.LANG_EXT.get(_lang, "bloomy.txt"))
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


async def resolve_file_payload(req, guild_id, user_id, user_text):
    """(filename, content) for a file request, or (filename, '').

    Known content (last code in memory/history) is sent as-is; a topic
    request generates the file body with the model (content only).
    """
    history = recent_history(guild_id, user_id)
    content, hint = last_file_content.get((guild_id, user_id), ("", ""))
    if not content:
        content, hint = filesend.last_content(history)
    filename = req.filename or hint or "bloomy.txt"
    if content:
        return filename, content
    topic = (req.topic or "").strip()
    # Bare «عطني الملف» with nothing known: do not invent a file.
    if not topic or filesend.normalize(topic) in (
            "عطني الملف مو الرساله", "عطني الملف", "الملف", "كملف"):
        return filename, ""
    answer = await build_ai_response(
        guild_id, user_id,
        "المستخدم طلب ملفًا. اكتب محتوى الملف فقط، كاملًا وجاهزًا "
        f"للحفظ باسم {filename}، بدون أي شرح أو مقدمة أو وعد بالإرسال. "
        f"الطلب: {topic}",
        save_history=False,
    )
    _lang, code = filesend.extract_code(answer)
    return filename, (code or filesend.strip_file_claim(answer)).strip()


async def send_real_file(message, guild_id, user_id, user_text, req):
    """Send the requested file as a real attachment. True if handled."""
    filename, content = await resolve_file_payload(
        req, guild_id, user_id, user_text)
    if not content:
        reply = ("أبشر أرسله لك ملف فعليًا، بس وش محتواه؟ "
                 "اكتب لي الكود/النص أو اطلبه أول، وبعدها قول "
                 "«عطني الملف» وأرسله مرفقًا على طول 📎")
        await message.reply(reply, mention_author=False)
        save_exchange(guild_id, user_id, user_text, reply)
        return True
    file = discord.File(fp=io.BytesIO(content.encode("utf-8")),
                        filename=filename)
    caption = f"📎 تفضل، ذا الملف فعليًا: `{filename}`"
    sent = await message.reply(caption, file=file, mention_author=False)
    logger.info("File sent as attachment | filename=%s bytes=%d",
                filename, len(content.encode("utf-8")))
    brain.stats["files_sent"] = brain.stats.get("files_sent", 0) + 1
    last_file_content[(guild_id, user_id)] = (content, filename)
    save_exchange(guild_id, user_id, user_text,
                  f"[أرسلت ملف: {filename}]\n```\n{content[:1500]}\n```")
    await seed_feedback_reactions(sent)
    return True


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


class ServerConfirmView(GuardedView):
    """Confirmation buttons for builder/destructive server actions.

    Only the original requester can confirm, by button OR by typing
    «نفذ»/«نعم» in the same channel (text fallback). 10-minute timeout;
    on expiry the message says how to re-request instead of silently
    losing the button.
    """

    def __init__(self, action, guild, requester, current_channel, original_text):
        super().__init__(timeout=CONFIRM_TIMEOUT_SECONDS)
        self.action = action
        self.guild = guild
        self.requester = requester
        self.current_channel = current_channel
        self.original_text = original_text
        self.message = None
        self.resolved = False
        if action.kind == "build_server":
            self.confirm.label = "✅ تنفيذ الكل"
        self.key = (
            guild.id if guild else 0,
            current_channel.id if current_channel else 0,
            requester.id,
        )
        pending_confirmations[self.key] = self

    def _unregister(self):
        if pending_confirmations.get(self.key) is self:
            pending_confirmations.pop(self.key, None)

    async def interaction_check(self, interaction):
        if interaction.user.id != self.requester.id:
            await interaction.response.send_message(
                "التأكيد لصاحب الطلب فقط.", ephemeral=True
            )
            return False
        return True

    async def execute_once(self):
        """Run the action exactly once; returns result message or None."""
        if self.resolved:
            return None
        self.resolved = True
        self._unregister()
        result = await run_server_action(
            self.action, self.guild, self.requester,
            current_channel=self.current_channel, confirmed=True,
        )
        save_exchange(
            self.guild.id, self.requester.id, self.original_text, result.message
        )
        self.stop()
        return result.message

    async def cancel_once(self):
        if self.resolved:
            return None
        self.resolved = True
        self._unregister()
        save_exchange(
            self.guild.id, self.requester.id, self.original_text,
            "تم إلغاء إجراء إدارة السيرفر.",
        )
        self.stop()
        return "❌ تم الإلغاء، ما نفّذت شي."

    @discord.ui.button(label="✅ تنفيذ", style=discord.ButtonStyle.danger)
    async def confirm(self, interaction, button):
        await interaction.response.defer()
        message = await self.execute_once()
        if message is not None:
            await interaction.edit_original_response(content=message, view=None)

    @discord.ui.button(label="❌ إلغاء", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction, button):
        message = await self.cancel_once()
        if message is not None:
            await interaction.response.edit_message(content=message, view=None)

    async def on_timeout(self):
        self._unregister()
        if self.resolved or self.message is None:
            return
        self.resolved = True
        try:
            await self.message.edit(
                content=(
                    "⌛ انتهت مهلة التأكيد (10 دقائق)، ما نفّذت شي.\n"
                    f"إذا لسى تبغاه، اكتب ثاني: «{self.original_text}» "
                    "وبيطلع لك زر التأكيد من جديد."
                ),
                view=None,
            )
        except discord.HTTPException:
            pass


def confirmation_footer(action):
    label = "✅ تنفيذ الكل" if action.kind == "build_server" else "✅ تنفيذ"
    return (f"\nاضغط {label} أو ❌ إلغاء، أو اكتب «نفذ» هنا "
            "(عندك 10 دقائق).")


async def send_server_confirmation(message, action, guild, requester,
                                   current_channel, original_text, text):
    """Send a plan/confirmation with the view ALWAYS attached.

    Long text is chunked and the buttons ride on the LAST chunk, so the
    ✅ button can never be lost to the 2000-char limit.
    """
    view = ServerConfirmView(action, guild, requester, current_channel,
                             original_text)
    sent = await send_channel_reply(
        message, text + confirmation_footer(action), view=view
    )
    view.message = sent
    return sent


async def send_server_confirmation_interaction(interaction, action, text,
                                               original_text):
    view = ServerConfirmView(
        action, interaction.guild, interaction.user,
        interaction.channel, original_text,
    )
    sent = None
    chunks = chunk_text(text + confirmation_footer(action))
    for index, part in enumerate(chunks):
        sent = await interaction.followup.send(
            part, view=view if index == len(chunks) - 1 else None, wait=True,
        )
    view.message = sent
    return sent


async def handle_text_confirmation(message, user_text):
    """Typed «نفذ»/«لا» resolving a pending confirmation. True if handled."""
    decision = parse_text_confirmation(user_text)
    if decision is None:
        return False
    key = (
        message.guild.id if message.guild else 0,
        message.channel.id,
        message.author.id,
    )
    view = pending_confirmations.get(key)
    if view is None:
        return False
    async with message.channel.typing():
        result_text = await (view.execute_once() if decision
                             else view.cancel_once())
    if result_text is None:
        return True
    sent = await send_channel_reply(message, result_text)
    # Remove the now-dead buttons from the plan message too.
    if view.message is not None:
        try:
            await view.message.edit(view=None)
        except discord.HTTPException:
            pass
    await maybe_react(message, user_text,
                      forced_emoji="🛡️" if decision else "❌")
    return True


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
        await send_server_confirmation(
            message, action, message.guild, message.author,
            message.channel, user_text, correction + "\n\n" + result.message,
        )
    else:
        text = correction + "\n\n" + result.message
        await send_channel_reply(message, text)
        save_exchange(guild_id, message.author.id, user_text, text)


async def process_ai_message(message, user_message):
    guild_id = message.guild.id if message.guild else 0
    # Typed confirmation for a pending plan («نفذ» / «لا») — before
    # cooldown/AI so the fallback always works.
    if await handle_text_confirmation(message, user_message):
        return
    # Server awareness («وش تقدر تشوف بالسيرفر؟») from real guild data,
    # deterministic — never the LLM guessing/nonsense.
    info_kind = detect_server_info_request(user_message)
    if info_kind:
        reply = format_server_info(message.guild, info_kind)
        await send_channel_reply(message, reply)
        save_exchange(guild_id, message.author.id, user_message, reply)
        await maybe_react(message, user_message, forced_emoji="👀")
        return
    # 5.3 real file sending («عطني الملف مو الرسالة») and «تمام» after
    # an unfulfilled file promise — deterministic, before the model.
    _history = recent_history(guild_id, message.author.id)
    file_req = filesend.detect_file_request(user_message, _history) or \
        filesend.affirmation_file_request(user_message, _history)
    if file_req is not None:
        async with message.channel.typing():
            await send_real_file(message, guild_id, message.author.id,
                                 user_message, file_req)
        await maybe_react(message, user_message, forced_emoji="📎")
        return
    if await natural_voice_request(message, user_message):
        return
    if await natural_feature_request(message, user_message):
        return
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
    wait = cooldown_wait(message.author.id)
    if wait > 0:
        await message.reply(
            f"هدّي شوي 😄 انتظر {wait:.0f} ثواني قبل الطلب الجاي.",
            mention_author=False,
        )
        return
    if not user_inflight.try_acquire(message.author.id):
        await message.reply(
            "عندك طلبات كثيرة شغالة عندي الحين 😄 خلّص واحد منها وارجع لي.",
            mention_author=False,
        )
        return
    loading = None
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
                await send_server_confirmation(
                    message, server_action, message.guild,
                    message.author, message.channel, user_message,
                    result.message,
                )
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
                if prior.content.strip() or prior.attachments:
                    body = prior.content[:500] or "[مرفق صورة]"
                    speaker = ("Bloomy (أنت)" if bot.user
                               and prior.author.id == bot.user.id
                               else prior.author.display_name)
                    group_lines.append(f"{speaker}: {body}")
                    if not prior.author.bot:
                        active_speakers.add(prior.author.id)
            group_lines.reverse()
        prompt = user_message or ("حلّل الصورة المرفقة ووصف محتواها." if images else "مرحباً!")
        prompt = format_group_prompt(
            group_lines, message.author.display_name, prompt
        )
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
        # 5.3 claim guard: a promise/claim of sending a file with no
        # attachment becomes a REAL file send, never a bare promise.
        if filesend.claims_file_send(answer):
            logger.warning(
                "Fake file-send claim intercepted | user_text=%r",
                str(user_message)[:120])
            brain.stats["fake_file_claims_blocked"] = (
                brain.stats.get("fake_file_claims_blocked", 0) + 1)
            _lang, _code = filesend.extract_code(answer)
            if _code.strip():
                last_file_content[(guild_id, message.author.id)] = (
                    _code, filesend.LANG_EXT.get(_lang, "bloomy.txt"))
            req = filesend.FileRequest(
                filename=filesend.infer_filename(
                    user_message, _history, answer),
                topic=user_message, reason="claim guard")
            await send_real_file(message, guild_id, message.author.id,
                                 user_message, req)
            await maybe_react(message, user_message, forced_emoji="📎")
            return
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
        user_inflight.release(message.author.id)

class ResponseActions(GuardedView):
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
            if claims_server_execution(answer):
                guild_obj = bot.get_guild(self.guild_id) if self.guild_id else None
                if guild_obj is not None and Config.SERVER_MANAGEMENT:
                    action = parse_server_action("اصنع كل شي")
                    result = await run_server_action(
                        action, guild_obj, interaction.user,
                        current_channel=interaction.channel,
                    )
                    if result.status == "confirm_needed":
                        view = ServerConfirmView(
                            action, guild_obj, interaction.user,
                            interaction.channel, self.original_prompt,
                        )
                        text = (guard_server_claim(answer) + "\n\n"
                                + result.message
                                + confirmation_footer(action))
                        chunks = chunk_text(text)
                        await interaction.message.edit(
                            content=chunks[0],
                            view=view if len(chunks) == 1 else None,
                        )
                        sent = interaction.message
                        for extra in chunks[1:]:
                            sent = await interaction.followup.send(
                                extra,
                                view=view if extra is chunks[-1] else None,
                                wait=True,
                            )
                        view.message = sent
                        return
                answer = guard_server_claim(answer)
                chunks = chunk_text(answer)
                await interaction.message.edit(content=chunks[0], view=self)
                for extra in chunks[1:]:
                    await interaction.followup.send(extra)
                return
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

    @discord.ui.button(label="نكتة", style=discord.ButtonStyle.secondary, emoji="😂")
    async def quick_joke(self, interaction, button):
        await interaction.response.send_message(feat.fun_result("joke"))

    @discord.ui.button(label="شخصياتي", style=discord.ButtonStyle.secondary, emoji="🎭")
    async def edit_personality(self, interaction, button):
        await interaction.response.send_message("افتح `/personalities` لتغيير شخصيتك. الشخصيات المشتركة لا يمكن تعديلها من هذا الزر.", ephemeral=True)


class BloomyBot(commands.Bot):
    async def setup_hook(self):
        # 5.4: no stray task/event exception may kill the process.
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(
            lambda _loop, ctx: logger.error(
                "Loop exception (bot stays up): %s",
                ctx.get("message"), exc_info=ctx.get("exception")))
        start_background_tasks()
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
music_manager = music_mod.MusicManager(
    bot,
    idle_seconds=Config.MUSIC_IDLE_SECONDS,
    default_volume=max(0, min(100, Config.MUSIC_DEFAULT_VOLUME)) / 100,
    max_queue=Config.MUSIC_MAX_QUEUE,
    ffmpeg_path=Config.FFMPEG_PATH,
)


@bot.event
async def on_ready():
    logger.info(
        "%s online | version=%s | user_id=%s | servers=%s | model=%s | "
        "auto_image=%s auto_search=%s server_mgmt=%s reactions=%s "
        "feedback=%s image_model=%s voice_available=%s "
        "file_send=True voice_diag=True ffmpeg=%s "
        "models_total=%s models_pages=%s models_available=%s "
        "models_gateway_paid=%s error_guard=True",
        Config.BOT_NAME, BLOOMY_VERSION,
        bot.user.id if bot.user else "unknown",
        len(bot.guilds),
        brain.get_model_name(),
        Config.AUTO_IMAGE, Config.AUTO_SEARCH, Config.SERVER_MANAGEMENT,
        Config.REACTIONS_ENABLED, Config.FEEDBACK_REACTIONS,
        Config.CF_IMAGE_MODEL,
        music_mod.voice_available(Config.FFMPEG_PATH)[0],
        "found" if music_mod.ffmpeg_probe(Config.FFMPEG_PATH)[0]
        else "missing",
        len(MODEL_CATALOG),
        len(model_pages()),
        brain.available_model_count(),
        brain.gateway_model_count(),
    )
    _ff_found, _ff_version = music_mod.ffmpeg_probe(Config.FFMPEG_PATH)
    logger.info("ffmpeg probe | found=%s version=%r opus=%s",
                _ff_found, _ff_version, music_mod.opus_loaded())
    _vok, _vreasons = music_mod.voice_available(Config.FFMPEG_PATH)
    if not _vok:
        logger.warning(
            "Voice/music unavailable: %s | To enable on Wispbyte set panel "
            "variable PY_PACKAGES=yt-dlp==2026.12.12 PyNaCl==1.6.2 "
            "davey==0.2.1 imageio-ffmpeg==0.6.0 then restart once. Core bot works without it.",
            "; ".join(_vreasons),
        )


@bot.event
async def on_error(event_method, *args, **kwargs):
    # discord.py default re-raises in some paths; log and stay alive.
    logger.exception("Event error in %s (bot stays up)", event_method)


@bot.event
async def on_voice_state_update(member, before, after):
    """5.4: bot disconnected/kicked/moved — clean playback state so
    the next message never touches a dead voice_client."""
    try:
        if bot.user and member.id == bot.user.id:
            if before.channel is not None and after.channel is None:
                music_manager.handle_disconnect(member.guild.id)
                logger.info("Bot left voice in guild=%s; state cleaned",
                            member.guild.id)
    except Exception:
        logger.exception("on_voice_state_update guard")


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
    try:
        await _on_message_inner(message)
    except Exception:
        logger.exception("on_message failed (bot stays up)")
        try:
            await message.reply(
                "صار خطأ بسيط وأنا أعالج رسالتك، ما طحت 🙏 "
                "أعد إرسالها.", mention_author=False)
        except Exception:
            pass


async def _on_message_inner(message):
    if message.author.bot or not bot.user:
        return

    if message.guild:
        if await feature_message_hooks(message):
            return
        # A typed «نفذ» for a pending plan works without mentioning Bloomy.
        plain = re.sub(rf"<@!?{bot.user.id}>", "", message.content).strip()
        if parse_text_confirmation(plain) is not None and (
                message.guild.id, message.channel.id, message.author.id
        ) in pending_confirmations:
            await handle_text_confirmation(message, plain)
            return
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
        # 5.2: each member gets their own task — answered in parallel,
        # nobody waits in a queue behind another member.
        task = asyncio.create_task(process_ai_message(message, user_text))
        chat_tasks.add(task)
        task.add_done_callback(chat_tasks.discard)
        task.add_done_callback(_log_task_exception)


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
        await send_server_confirmation_interaction(
            interaction, action, correction + "\n\n" + result.message,
            user_text,
        )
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
    info_kind = detect_server_info_request(message)
    if info_kind:
        reply = format_server_info(interaction.guild, info_kind)
        sent = None
        for part in chunk_text(reply):
            sent = await interaction.followup.send(part, wait=True)
        save_exchange(guild_id, user_id, message, reply)
        return
    wait = cooldown_wait(user_id)
    if wait > 0:
        await interaction.followup.send(
            f"انتظر {wait:.0f} ثواني قبل الطلب الجاي.", ephemeral=True
        )
        return
    if not user_inflight.try_acquire(user_id):
        await interaction.followup.send(
            "عندك طلبات كثيرة شغالة عندي الحين 😄 خلّص واحد منها وارجع لي.",
            ephemeral=True,
        )
        return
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
                await send_server_confirmation_interaction(
                    interaction, server_action, result.message, message,
                )
            else:
                await interaction.followup.send(result.message)
                save_exchange(guild_id, user_id, message, result.message)
            return
        # 5.3 real file sending inside /chat too.
        _hist = recent_history(guild_id, user_id)
        file_req = filesend.detect_file_request(message, _hist) or \
            filesend.affirmation_file_request(message, _hist)
        if file_req is not None:
            filename, content = await resolve_file_payload(
                file_req, guild_id, user_id, message)
            if content:
                file = discord.File(
                    fp=io.BytesIO(content.encode("utf-8")),
                    filename=filename)
                sent = await interaction.followup.send(
                    f"📎 تفضل، ذا الملف فعليًا: `{filename}`",
                    file=file, wait=True)
                brain.stats["files_sent"] = (
                    brain.stats.get("files_sent", 0) + 1)
                last_file_content[(guild_id, user_id)] = (content, filename)
                save_exchange(guild_id, user_id, message,
                              f"[أرسلت ملف: {filename}]")
                await seed_feedback_reactions(sent)
            else:
                await interaction.followup.send(
                    "أبشر أرسله ملف فعليًا، بس وش محتواه؟ اكتب الكود/النص "
                    "أو اطلبه أول وبعدها قول «عطني الملف» 📎")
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
        user_inflight.release(user_id)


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
        color=bui.BRAND,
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


class PersonalityPanel(GuardedView):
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
        color=bui.BRAND,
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
        color=bui.BRAND,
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
        color=bui.BRAND,
    )
    await interaction.response.send_message(embed=embed, ephemeral=True)



def models_embed(active, page):
    """One section per page: nothing truncated by embed/select caps."""
    pages = model_pages()
    page = max(0, min(page, len(pages) - 1))
    title, entries = pages[page]
    lines = []
    for entry in entries:
        mark = "✅ " if entry["id"] == active else "• "
        vision = " 👁️" if entry["vision"] else ""
        lines.append(f"{mark}**{entry.get('label', entry['id'])}** "
                     f"`{entry['id']}`{vision}")
    return discord.Embed(
        title="☁️ نماذج Bloomy — كلها عبر Cloudflare",
        description=(
            f"النموذج الحالي لهذا السيرفر: `{active}`\n"
            f"إجمالي النماذج: **{len(MODEL_CATALOG)}** "
            f"(مجاني فعليًا: {brain.available_model_count()} | "
            f"Gateway: {brain.gateway_model_count()})\n"
            f"صفحة {page + 1} من {len(pages)} — تنقّل بالأزرار "
            f"تحت عشان تشوف الكل، ومنها Google وOpenAI العشرة.\n\n"
            f"**{title}:**\n" + "\n".join(lines)
            + "\n\nنماذج Gateway تشتغل بحساب Cloudflare نفسه بدون "
              "مفاتيح خارجية، لكنها مدفوعة برصيد Gateway؛ بدون رصيد "
              "يرجع البوت للنموذج الأساسي وينبّهك بصدق."
        ),
        color=bui.BRAND,
    )


class ModelSelectView(GuardedView):
    """Admin-only runtime switch, paginated by section (5.4).

    5.3 put all 24 models in one select + one embed; the embed text
    was truncated at 4000 chars and the Google/OpenAI ten sat at the
    cut end — Hamoud never saw them. Now each page is one section,
    every select holds <=25 options, and prev/next reaches all."""

    def __init__(self, guild_id, current_model, page=0):
        super().__init__(timeout=300)
        self.guild_id = guild_id
        self.current_model = current_model
        self.pages = model_pages()
        self.page = max(0, min(page, len(self.pages) - 1))
        self._build()

    def _build(self):
        self.clear_items()
        title, entries = self.pages[self.page]
        options = []
        for entry in entries[:25]:
            label = (entry.get("label") or entry["id"].split("/")[-1])[:90]
            if entry.get("gateway"):
                label += " 🌐💳"
            elif entry["paid"]:
                label += " 💳"
            options.append(discord.SelectOption(
                label=label[:100],
                value=entry["id"],
                description=entry["desc"][:100],
                default=(entry["id"] == self.current_model),
            ))
        select = discord.ui.Select(
            placeholder=f"{title} — اختر نموذجًا (إدارة فقط)"[:150],
            options=options,
            row=0,
        )
        select.callback = self.select_callback
        self.add_item(select)
        prev_btn = discord.ui.Button(
            label="◀ السابق", style=discord.ButtonStyle.secondary,
            row=1, disabled=self.page == 0)
        prev_btn.callback = self.prev_callback
        self.add_item(prev_btn)
        page_btn = discord.ui.Button(
            label=f"صفحة {self.page + 1}/{len(self.pages)}",
            style=discord.ButtonStyle.secondary, row=1, disabled=True)
        self.add_item(page_btn)
        next_btn = discord.ui.Button(
            label="التالي ▶", style=discord.ButtonStyle.primary,
            row=1, disabled=self.page >= len(self.pages) - 1)
        next_btn.callback = self.next_callback
        self.add_item(next_btn)
        reset = discord.ui.Button(
            label="رجوع لافتراضي .env",
            style=discord.ButtonStyle.secondary, row=2)
        reset.callback = self.reset_callback
        self.add_item(reset)

    async def _goto(self, interaction, page):
        self.page = max(0, min(page, len(self.pages) - 1))
        self._build()
        await interaction.response.edit_message(
            embed=models_embed(self.current_model, self.page), view=self)

    async def prev_callback(self, interaction):
        await self._goto(interaction, self.page - 1)

    async def next_callback(self, interaction):
        await self._goto(interaction, self.page + 1)

    async def select_callback(self, interaction):
        if not await require_admin(interaction):
            return
        selected = interaction.data["values"][0]
        entry = catalog_entry(selected)
        if entry is None:
            await interaction.response.send_message(
                "نموذج غير معروف.", ephemeral=True)
            return
        set_guild_setting(self.guild_id, "cf_text_model", selected)
        self.current_model = selected
        if entry.get("gateway"):
            warning = (
                "\n🌐 ذا نموذج شريك عبر Cloudflare AI Gateway: يشتغل "
                "بحساب Cloudflare نفسه بدون مفتاح خارجي، لكنه يحتاج "
                "رصيد AI Gateway (مو Neurons المجانية). إذا ما فيه "
                "رصيد بيرجع البوت تلقائيًا للنموذج الأساسي وينبّهك.")
        elif entry["paid"]:
            warning = (
                "\n⚠️ هذا النموذج يحتاج خطة Workers Paid؛ إذا حسابك "
                "مجاني بيرجع البوت تلقائياً للاحتياطي المجاني.")
        else:
            warning = ""
        self._build()
        await interaction.response.edit_message(
            embed=models_embed(selected, self.page), view=self)
        await interaction.followup.send(
            f"تم تبديل نموذج النص في هذا السيرفر إلى `{selected}`.{warning}",
            ephemeral=True)

    async def reset_callback(self, interaction):
        if not await require_admin(interaction):
            return
        set_guild_setting(self.guild_id, "cf_text_model", "")
        self.current_model = Config.CF_MODEL
        self._build()
        await interaction.response.edit_message(
            embed=models_embed(self.current_model, self.page), view=self)
        await interaction.followup.send(
            f"رجعنا لافتراضي .env: `{Config.CF_MODEL}`.", ephemeral=True)


@bot.tree.command(name="models", description="كل النماذج عبر Cloudflare وتبديل نموذج السيرفر")
async def models_command(interaction: discord.Interaction):
    guild_id = interaction.guild_id or 0
    current = ""
    if guild_id:
        current = get_guild_setting(guild_id, "cf_text_model", "") or ""
    active = current if catalog_entry(current) else Config.CF_MODEL
    # Open on the page containing the active model.
    page = 0
    for i, (_title, entries) in enumerate(model_pages()):
        if any(e["id"] == active for e in entries):
            page = i
            break
    view = ModelSelectView(guild_id, active, page) if guild_id else None
    await interaction.response.send_message(
        embed=models_embed(active, page), view=view, ephemeral=True)


@bot.tree.command(name="stats", description="إحصائيات تشغيل Bloomy")
async def stats_command(interaction: discord.Interaction):
    stats = brain.get_stats()
    uptime = int(stats["uptime_seconds"])
    hours, rem = divmod(uptime, 3600)
    minutes, seconds = divmod(rem, 60)
    last = stats["last_latency"]
    embed = discord.Embed(title="📊 إحصائيات Bloomy AI", color=bui.BRAND)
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



# ======================================================================
# BloomyAI 5.0 features: check-ins, reminders, welcome, XP, fun,
# utility, automod-lite, user facts, giveaways, polls, permissions,
# bot profile / nicknames. Logic in core/features.py, embeds in core/ui.py.
# ======================================================================

import datetime as _dt

_recent_by_author = {}


def _guild_bool(guild_id, key, default):
    raw = get_guild_setting(guild_id, key, "")
    if raw == "":
        return default
    return str(raw).lower() in ("1", "true", "yes", "on")


def _is_guild_admin(member):
    perms = getattr(member, "guild_permissions", None)
    return bool(perms and (perms.administrator or perms.manage_guild))


async def feature_message_hooks(message):
    """Automod + XP + facts + owner-activity. True = message consumed."""
    guild = message.guild
    if guild.owner_id == message.author.id:
        owner_last_active[guild.id] = time.time()
    # Automod lite (off by default, owner/admins whitelisted).
    if (_guild_bool(guild.id, "automod", Config.AUTOMOD_DEFAULT)
            and message.author.id != guild.owner_id
            and not _is_guild_admin(message.author)):
        key = (guild.id, message.author.id)
        recent = _recent_by_author.get(key, [])
        reason = feat.automod_check(message.content, recent)
        _recent_by_author[key] = (recent + [message.content])[-5:]
        if reason:
            try:
                await message.delete()
            except discord.HTTPException:
                pass
            warn = {"invite": "روابط الدعوات ممنوعة هنا 🚫",
                    "caps": "هدّي الكابس شوي 😄",
                    "spam": "لا تكرر نفس الرسالة 🙏",
                    "links": "روابط كثيرة مرة وحدة 🚫"}[reason]
            try:
                await message.channel.send(f"{message.author.mention} {warn}",
                                           delete_after=8)
            except discord.HTTPException:
                pass
            brain.stats["automod_actions"] = brain.stats.get("automod_actions", 0) + 1
            return True
    # User facts («اسمي/احب/اكره») — silent learning.
    if Config.FACTS_ENABLED and message.content:
        for fact in feat.extract_facts(message.content):
            store.add_fact(guild.id, message.author.id, fact)
    # XP / leveling.
    if Config.XP_ENABLED and message.content.strip():
        result = store.award_xp(guild.id, message.author.id,
                                Config.XP_PER_MESSAGE, Config.XP_COOLDOWN_SECONDS)
        if result and result["leveled_up"] and result["level"] > 0:
            try:
                await message.channel.send(embed=bui.make_embed(
                    "🎉 مستوى جديد!",
                    f"{message.author.mention} وصل مستوى **{result['level']}** 🏆"))
            except discord.HTTPException:
                pass
    return False


@bot.event
async def on_member_join(member):
    guild = member.guild
    if not (Config.WELCOME_ENABLED and _guild_bool(guild.id, "welcome", True)):
        return
    channel_id = get_guild_setting(guild.id, "welcome_channel", "")
    channel = guild.get_channel(int(channel_id)) if str(channel_id).isdigit() else None
    if channel is None:
        channel = guild.system_channel or next(
            (c for c in guild.text_channels
             if c.permissions_for(guild.me).send_messages), None)
    if channel is not None:
        text = get_guild_setting(guild.id, "welcome_text", "") or None
        try:
            await channel.send(
                content=member.mention,
                embed=bui.welcome_embed(member.display_name, guild.name, text,
                                        member.display_avatar.url))
        except discord.HTTPException:
            pass
    role_id = get_guild_setting(guild.id, "welcome_role", "")
    if str(role_id).isdigit():
        role = guild.get_role(int(role_id))
        if role is not None:
            try:
                await member.add_roles(role, reason="Bloomy welcome auto-role")
            except discord.HTTPException:
                pass


def _checkin_channel(guild):
    cid = get_guild_setting(guild.id, "checkin_channel", "")
    if str(cid).isdigit():
        ch = guild.get_channel(int(cid))
        if ch is not None:
            return ch
    bot_channel = memory.get_bot_channel(guild.id)
    if bot_channel:
        ch = guild.get_channel(bot_channel)
        if ch is not None:
            return ch
    return guild.system_channel or next(
        (c for c in guild.text_channels
         if c.permissions_for(guild.me).send_messages), None)


async def send_checkin(guild, manual=False):
    owner = guild.owner
    channel = _checkin_channel(guild)
    if owner is None or channel is None:
        return False
    state = store.checkin_state(guild.id)
    text = feat.pick_checkin(state["recent"])
    if Config.CHECKIN_LLM and not manual:
        try:
            text = await brain.generate(
                message="اكتب رسالة قصيرة مرحة بالعامية السعودية تسأل فيها صاحب "
                        "السيرفر عن حاله ويومه، سطر واحد بس، بدون منشن.",
                history=[], bot_name=Config.BOT_NAME)
        except Exception:
            pass
    try:
        await channel.send(f"{owner.mention} {text}")
    except discord.HTTPException:
        return False
    now = time.time()
    day = _dt.datetime.now(feat.RIYADH).strftime("%Y-%m-%d")
    count = state["count"] + 1 if state["day"] == day else 1
    store.save_checkin(
        guild.id, now, day, count, state["recent"] + [text],
        now + feat.next_checkin_delay(Config.CHECKIN_MIN_HOURS,
                                      Config.CHECKIN_MAX_HOURS))
    brain.stats["checkins"] = brain.stats.get("checkins", 0) + 1
    return True


async def _reminder_loop():
    await bot.wait_until_ready()
    while not bot.is_closed():
        try:
            for r in store.due_reminders(time.time()):
                channel = bot.get_channel(r["channel_id"])
                if channel is not None:
                    try:
                        await channel.send(
                            f"⏰ <@{r['user_id']}> تذكير: **{r['text']}**")
                    except discord.HTTPException:
                        pass
        except Exception:
            logger.exception("reminder loop")
        await asyncio.sleep(30)


async def _checkin_loop():
    await bot.wait_until_ready()
    while not bot.is_closed():
        try:
            now = time.time()
            now_dt = _dt.datetime.now(feat.RIYADH)
            for guild in list(bot.guilds):
                enabled = (Config.CHECKIN_ENABLED
                           and _guild_bool(guild.id, "checkin", True))
                state = store.checkin_state(guild.id)
                if not state["next_at"]:
                    store.save_checkin(
                        guild.id, state["last_at"], state["day"], state["count"],
                        state["recent"],
                        now + feat.next_checkin_delay(Config.CHECKIN_MIN_HOURS,
                                                      Config.CHECKIN_MAX_HOURS))
                    continue
                due, _why = feat.checkin_due(
                    state, now, now_dt, owner_last_active.get(guild.id),
                    enabled=enabled, quiet_start=Config.CHECKIN_QUIET_START,
                    quiet_end=Config.CHECKIN_QUIET_END,
                    cap=Config.CHECKIN_DAILY_CAP)
                if due:
                    await send_checkin(guild)
        except Exception:
            logger.exception("checkin loop")
        await asyncio.sleep(60)


async def _giveaway_loop():
    await bot.wait_until_ready()
    while not bot.is_closed():
        try:
            for g in store.due_giveaways(time.time()):
                channel = bot.get_channel(g["channel_id"])
                winner = feat.pick_winner(g["entries"])
                if channel is None:
                    continue
                if winner:
                    text = (f"🎉 انتهى السحب على **{g['prize']}**! "
                            f"الفائز: <@{winner}> مبروك 🏆")
                else:
                    text = f"🎁 انتهى السحب على **{g['prize']}** بدون مشاركين 😅"
                try:
                    await channel.send(text)
                    if g["message_id"]:
                        msg = await channel.fetch_message(g["message_id"])
                        await msg.edit(embed=bui.make_embed("🎁 انتهى السحب", text),
                                       view=None)
                except discord.HTTPException:
                    pass
        except Exception:
            logger.exception("giveaway loop")
        await asyncio.sleep(30)


def start_background_tasks():
    for coro in (_reminder_loop, _checkin_loop, _giveaway_loop):
        task = bot.loop.create_task(coro())
        task.add_done_callback(_log_task_exception)


async def natural_feature_request(message, user_message):
    """Check-in control / reminders / fun / nickname by natural language."""
    guild_id = message.guild.id if message.guild else 0
    # Nickname («غير نكنيمي الى...» / «غير اسمك الى...»)
    nick = feat.detect_nickname_request(user_message)
    if nick and message.guild:
        kind, name = nick
        try:
            if kind == "self":
                await message.author.edit(nick=name)
                reply = f"تم يا وحش، نكنيمك صار **{name}** 😎"
            else:
                if not (message.author.id == message.guild.owner_id
                        or _is_guild_admin(message.author)):
                    reply = "تغيير اسمي للإدارة بس 🙏"
                else:
                    await message.guild.me.edit(nick=name)
                    reply = f"تم! اسمي بالسيرفر صار **{name}** 🌸"
        except discord.HTTPException:
            reply = "ما قدرت أغيّره، غالبًا التسلسل الهرمي للرتب يمنعني 🙏"
        await message.reply(reply, mention_author=False)
        save_exchange(guild_id, message.author.id, user_message, reply)
        return True
    # Check-in control (owner-focused).
    ctrl = feat.detect_checkin_control(user_message)
    if ctrl and message.guild:
        if message.author.id != message.guild.owner_id and not _is_guild_admin(message.author):
            reply = "التحكم بالمنشنات لصاحب السيرفر والإدارة بس 🙏"
        elif ctrl == "now":
            ok = await send_checkin(message.guild, manual=True)
            reply = "تم، منشنتك وسألت عنك 👋" if ok else "ما لقيت روم أمنشنك فيه 🙏"
        elif ctrl == "off":
            set_guild_setting(guild_id, "checkin", "false")
            reply = "تمام، وقفت المنشنات والسؤال عنك 🤐 قل «اسأل عني كل شوي» إذا بغيتها ترجع."
        elif ctrl == "on":
            set_guild_setting(guild_id, "checkin", "true")
            reply = "أبشر! بأمنشنك وأسأل عنك من وقت لوقت 👋"
        else:
            state = store.checkin_state(guild_id)
            on = _guild_bool(guild_id, "checkin", True) and Config.CHECKIN_ENABLED
            reply = (f"المنشنات: {'شغالة ✅' if on else 'مطفية ❌'} | "
                     f"اليوم: {state['count']}/{Config.CHECKIN_DAILY_CAP} | "
                     f"هدوء ليلي {Config.CHECKIN_QUIET_START}:00–{Config.CHECKIN_QUIET_END}:00")
        await message.reply(reply, mention_author=False)
        save_exchange(guild_id, message.author.id, user_message, reply)
        return True
    # Reminders.
    if Config.REMINDERS_ENABLED:
        parsed = feat.parse_reminder(user_message)
        if parsed:
            due, what = parsed
            store.add_reminder(guild_id, message.channel.id,
                               message.author.id, what, due)
            when = _dt.datetime.fromtimestamp(due, feat.RIYADH).strftime("%Y-%m-%d %H:%M")
            reply = f"⏰ تم! بأذكرك بـ**{what}** الساعة {when} (بتوقيت السعودية)."
            await message.reply(reply, mention_author=False)
            save_exchange(guild_id, message.author.id, user_message, reply)
            return True
    # Fun.
    kind = feat.detect_fun(user_message)
    if kind:
        reply = feat.fun_result(kind)
        await message.reply(reply, mention_author=False)
        save_exchange(guild_id, message.author.id, user_message, reply)
        await maybe_react(message, user_message, forced_emoji="🎲")
        return True
    return False


# ------------------------------------------------------------- poll/giveaway views

class PollView(GuardedView):
    def __init__(self, question, options):
        super().__init__(timeout=86400)
        self.question, self.options = question, options
        self.votes = [0] * len(options)
        self.voters = {}
        for i, opt in enumerate(options):
            btn = discord.ui.Button(label=opt[:80], style=discord.ButtonStyle.primary)

            async def cb(interaction, i=i):
                prev = self.voters.get(interaction.user.id)
                if prev == i:
                    await interaction.response.send_message("صوتك مسجل أصلًا 👍", ephemeral=True)
                    return
                if prev is not None:
                    self.votes[prev] -= 1
                self.votes[i] += 1
                self.voters[interaction.user.id] = i
                await interaction.response.edit_message(
                    embed=bui.poll_embed(self.question, self.options, self.votes), view=self)
            btn.callback = cb
            self.add_item(btn)


class GiveawayView(GuardedView):
    def __init__(self, giveaway_id):
        super().__init__(timeout=None)
        self.giveaway_id = giveaway_id

    @discord.ui.button(label="🎉 شارك", style=discord.ButtonStyle.success,
                       custom_id="bloomy_giveaway_join")
    async def join(self, interaction, button):
        result = store.enter_giveaway(self.giveaway_id, interaction.user.id)
        if result is None:
            msg = "السحب انتهى خلاص 🎁"
        elif result:
            msg = "تم دخولك السحب، بالتوفيق 🍀"
        else:
            msg = "أنت داخل أصلًا 👍"
        await interaction.response.send_message(msg, ephemeral=True)


class HelpView(GuardedView):
    def __init__(self):
        super().__init__(timeout=600)
        select = discord.ui.Select(placeholder="اختر قسم المساعدة",
                                   options=bui.help_menu_options())

        async def cb(interaction):
            await interaction.response.edit_message(
                embed=bui.help_embed(select.values[0]), view=self)
        select.callback = cb
        self.add_item(select)


class PagerView(GuardedView):
    def __init__(self, title, lines, per_page=10):
        super().__init__(timeout=600)
        self.title, self.lines, self.per_page, self.page = title, lines, per_page, 0

    def embed(self):
        items, page, pages = bui.paginate(self.lines, self.page, self.per_page)
        self.page = page
        return bui.make_embed(self.title, "\n".join(items) or "—",
                              footer=f"{bui.FOOTER} | صفحة {page+1}/{pages}")

    @discord.ui.button(label="◀ السابق", style=discord.ButtonStyle.secondary)
    async def prev(self, interaction, button):
        self.page -= 1
        await interaction.response.edit_message(embed=self.embed(), view=self)

    @discord.ui.button(label="التالي ▶", style=discord.ButtonStyle.secondary)
    async def nxt(self, interaction, button):
        self.page += 1
        await interaction.response.edit_message(embed=self.embed(), view=self)


# ------------------------------------------------------------- 5.0 commands

@bot.tree.command(name="checkin", description="التحكم بمنشنات السؤال عن صاحب السيرفر")
@app_commands.choices(action=[
    app_commands.Choice(name="الحالة", value="status"),
    app_commands.Choice(name="تشغيل", value="on"),
    app_commands.Choice(name="إيقاف", value="off"),
    app_commands.Choice(name="منشني الحين", value="now")])
async def checkin_cmd(interaction: discord.Interaction, action: app_commands.Choice[str]):
    if not interaction.guild:
        await interaction.response.send_message("داخل سيرفر بس 🙏", ephemeral=True); return
    if action.value in ("on", "off", "now") and not (
            interaction.user.id == interaction.guild.owner_id or _is_guild_admin(interaction.user)):
        await interaction.response.send_message("لصاحب السيرفر والإدارة بس 🙏", ephemeral=True); return
    if action.value == "on":
        set_guild_setting(interaction.guild_id, "checkin", "true")
        text = "أبشر! المنشنات والسؤال عنك شغالة 👋"
    elif action.value == "off":
        set_guild_setting(interaction.guild_id, "checkin", "false")
        text = "تمام، وقفتها 🤐"
    elif action.value == "now":
        ok = await send_checkin(interaction.guild, manual=True)
        text = "تم، منشنتك وسألت عنك 👋" if ok else "ما لقيت روم مناسب 🙏"
    else:
        state = store.checkin_state(interaction.guild_id)
        on = _guild_bool(interaction.guild_id, "checkin", True) and Config.CHECKIN_ENABLED
        text = (f"الحالة: {'شغالة ✅' if on else 'مطفية ❌'}\n"
                f"اليوم: {state['count']}/{Config.CHECKIN_DAILY_CAP}\n"
                f"كل {Config.CHECKIN_MIN_HOURS:g}–{Config.CHECKIN_MAX_HOURS:g} ساعات تقريبًا، "
                f"هدوء {Config.CHECKIN_QUIET_START}:00–{Config.CHECKIN_QUIET_END}:00 بتوقيت السعودية")
    await interaction.response.send_message(
        embed=bui.make_embed("👋 السؤال عنك", text), ephemeral=True)


@bot.tree.command(name="remind", description="تذكير بعد مدة (مثال: 10m / ساعة / بكرة الساعة 5)")
@app_commands.describe(when="متى؟ مثال: 10m أو ساعة أو بكرة الساعة 5", text="نص التذكير")
async def remind_cmd(interaction: discord.Interaction, when: str, text: str):
    parsed = feat.parse_reminder(f"ذكرني {when} {text}") or (
        (time.time() + feat.parse_duration(when), text) if feat.parse_duration(when) else None)
    if not parsed:
        await interaction.response.send_message(
            embed=bui.error_embed("ما فهمت الوقت", "جرّب: `10m` أو `ساعة` أو `بكرة الساعة 5`"),
            ephemeral=True); return
    due, what = parsed
    store.add_reminder(interaction.guild_id or 0, interaction.channel_id,
                       interaction.user.id, what, due)
    when_txt = _dt.datetime.fromtimestamp(due, feat.RIYADH).strftime("%Y-%m-%d %H:%M")
    await interaction.response.send_message(
        embed=bui.success_embed("تم التذكير", f"⏰ **{what}** — {when_txt} (السعودية)"),
        ephemeral=True)


@bot.tree.command(name="welcome", description="إعداد رسالة الترحيب بالأعضاء الجدد")
@app_commands.checks.has_permissions(manage_guild=True)
@app_commands.choices(action=[
    app_commands.Choice(name="إعداد", value="setup"),
    app_commands.Choice(name="إيقاف", value="off"),
    app_commands.Choice(name="تشغيل", value="on")])
@app_commands.describe(channel="روم الترحيب", text="نص الترحيب ({user} و {server})",
                       role="رول تلقائي اختياري")
async def welcome_cmd(interaction: discord.Interaction, action: app_commands.Choice[str],
                      channel: discord.TextChannel = None, text: str = None,
                      role: discord.Role = None):
    if action.value == "off":
        set_guild_setting(interaction.guild_id, "welcome", "false")
        msg = "وقفنا الترحيب 🤐"
    else:
        set_guild_setting(interaction.guild_id, "welcome", "true")
        if channel:
            set_guild_setting(interaction.guild_id, "welcome_channel", channel.id)
        if text:
            set_guild_setting(interaction.guild_id, "welcome_text", text)
        if role:
            set_guild_setting(interaction.guild_id, "welcome_role", role.id)
        msg = "تم إعداد الترحيب 👋" + (f" في {channel.mention}" if channel else "")
    await interaction.response.send_message(embed=bui.success_embed("الترحيب", msg), ephemeral=True)


@bot.tree.command(name="automod", description="فلتر روابط الدعوات/السبام/الكابس")
@app_commands.checks.has_permissions(manage_guild=True)
@app_commands.choices(action=[
    app_commands.Choice(name="تشغيل", value="on"),
    app_commands.Choice(name="إيقاف", value="off")])
async def automod_cmd(interaction: discord.Interaction, action: app_commands.Choice[str]):
    set_guild_setting(interaction.guild_id, "automod",
                      "true" if action.value == "on" else "false")
    await interaction.response.send_message(embed=bui.success_embed(
        "الأوتومود", "شغال 🛡️ (الأونر والإدارة مستثنون)" if action.value == "on" else "مطفي 🤐"),
        ephemeral=True)


@bot.tree.command(name="rank", description="مستواك وXP")
@app_commands.describe(member="عضو آخر (اختياري)")
async def rank_cmd(interaction: discord.Interaction, member: discord.Member = None):
    target = member or interaction.user
    data = store.get_xp(interaction.guild_id or 0, target.id)
    level, in_level, needed = feat.xp_progress(data["xp"])
    rank = store.rank_of(interaction.guild_id or 0, target.id)
    await interaction.response.send_message(embed=bui.rank_embed(
        target.display_name, level, data["xp"], in_level, needed,
        data.get("messages", 0), rank, target.display_avatar.url))


@bot.tree.command(name="leaderboard", description="لوحة صدارة XP")
async def leaderboard_cmd(interaction: discord.Interaction):
    rows = []
    for r in store.leaderboard(interaction.guild_id or 0, 10):
        member = interaction.guild.get_member(r["user_id"]) if interaction.guild else None
        rows.append((member.display_name if member else str(r["user_id"]),
                     r["level"], r["xp"]))
    await interaction.response.send_message(embed=bui.leaderboard_embed(rows))


@bot.tree.command(name="poll", description="تصويت بأزرار")
@app_commands.describe(question="السؤال", options="الخيارات مفصولة بـ | (2-5)")
async def poll_cmd(interaction: discord.Interaction, question: str, options: str):
    opts = [o.strip() for o in options.split("|") if o.strip()][:5]
    if len(opts) < 2:
        await interaction.response.send_message(
            embed=bui.error_embed("خيارين على الأقل", "مثال: `إي | لا | يمكن`"), ephemeral=True)
        return
    await interaction.response.send_message(
        embed=bui.poll_embed(question, opts, [0] * len(opts)), view=PollView(question, opts))


@bot.tree.command(name="coin", description="ارم عملة")
async def coin_cmd(interaction: discord.Interaction):
    await interaction.response.send_message(feat.fun_result("coin"))


@bot.tree.command(name="dice", description="ارم نرد")
async def dice_cmd(interaction: discord.Interaction):
    await interaction.response.send_message(feat.fun_result("dice"))


@bot.tree.command(name="eightball", description="كرة الحظ")
@app_commands.describe(question="سؤالك")
async def eightball_cmd(interaction: discord.Interaction, question: str):
    await interaction.response.send_message(f"🎱 {question}\n{feat.fun_result('8ball')}")


@bot.tree.command(name="giveaway", description="سحب بجائزة")
@app_commands.checks.has_permissions(manage_guild=True)
@app_commands.describe(duration="المدة مثال 10m أو ساعة", prize="الجائزة")
async def giveaway_cmd(interaction: discord.Interaction, duration: str, prize: str):
    secs = feat.parse_duration(duration)
    if not secs:
        await interaction.response.send_message(
            embed=bui.error_embed("ما فهمت المدة", "جرّب `10m` أو `ساعة`"), ephemeral=True)
        return
    ends = time.time() + secs
    gid = store.add_giveaway(interaction.guild_id, interaction.channel_id,
                             prize, ends, interaction.user.id)
    ends_txt = _dt.datetime.fromtimestamp(ends, feat.RIYADH).strftime("%H:%M")
    await interaction.response.send_message(
        embed=bui.giveaway_embed(prize, ends_txt, [], interaction.user.display_name),
        view=GiveawayView(gid))
    msg = await interaction.original_response()
    store.set_giveaway_message(gid, msg.id)


@bot.tree.command(name="summarize", description="لخّص آخر رسائل الروم")
@app_commands.describe(count="عدد الرسائل (10-100)")
async def summarize_cmd(interaction: discord.Interaction, count: int = 50):
    await interaction.response.defer(thinking=True)
    lines = []
    async for m in interaction.channel.history(limit=max(10, min(count, 100))):
        if m.content.strip():
            lines.append(f"{m.author.display_name}: {m.content[:300]}")
    lines.reverse()
    if not lines:
        await interaction.followup.send("ما فيه رسائل ألخصها 😅"); return
    answer = await brain.generate(
        message="لخّص المحادثة ذي بالعامية السعودية بنقاط قصيرة، أهم المواضيع والقرارات:\n\n"
                + "\n".join(lines)[-8000:],
        history=[], bot_name=Config.BOT_NAME)
    await interaction.followup.send(embed=bui.make_embed("📝 ملخص الروم", answer[:4000]))


@bot.tree.command(name="translate", description="ترجم نص")
@app_commands.describe(text="النص", to="اللغة الهدف مثال: English / عربي / Español")
async def translate_cmd(interaction: discord.Interaction, text: str, to: str = "English"):
    await interaction.response.defer(thinking=True)
    answer = await brain.generate(
        message=f"Translate the following to {to}. Output ONLY the translation, "
                f"in a natural casual register:\n\n{text[:2000]}",
        history=[], bot_name=Config.BOT_NAME)
    await interaction.followup.send(embed=bui.make_embed("🌍 الترجمة", answer[:4000]))


@bot.tree.command(name="quote", description="احفظ أو اعرض اقتباسات")
@app_commands.choices(action=[
    app_commands.Choice(name="حفظ آخر رسالة", value="save"),
    app_commands.Choice(name="عرض", value="list")])
async def quote_cmd(interaction: discord.Interaction, action: app_commands.Choice[str]):
    if action.value == "list":
        lines = [f"**{q['author']}**: {q['content']}"
                 for q in store.quotes(interaction.guild_id or 0, 50)]
        view = PagerView("💬 الاقتباسات", lines)
        await interaction.response.send_message(embed=view.embed(), view=view)
        return
    target = None
    async for m in interaction.channel.history(limit=10):
        if not m.author.bot and m.content.strip():
            target = m; break
    if target is None:
        await interaction.response.send_message("ما لقيت رسالة أحفظها 😅", ephemeral=True); return
    store.add_quote(interaction.guild_id or 0, target.author.display_name,
                    target.content, interaction.user.id)
    await interaction.response.send_message(embed=bui.success_embed(
        "انحفظ الاقتباس", f"**{target.author.display_name}**: {target.content[:500]}"))


@bot.tree.command(name="memory", description="وش أتذكره عنك")
@app_commands.choices(action=[
    app_commands.Choice(name="عرض", value="view"),
    app_commands.Choice(name="مسح", value="clear")])
async def memory_cmd(interaction: discord.Interaction, action: app_commands.Choice[str]):
    if action.value == "clear":
        store.clear_facts(interaction.guild_id or 0, interaction.user.id)
        await interaction.response.send_message(
            embed=bui.success_embed("انمسحت", "نسيت كل الحقائق عنك 🧠"), ephemeral=True)
        return
    facts = store.facts(interaction.guild_id or 0, interaction.user.id)
    await interaction.response.send_message(embed=bui.make_embed(
        "🧠 وش أتذكره عنك",
        "\n".join("- " + f for f in facts) or "لسى ما تعلمت عنك شي، قل لي «اسمي...» أو «احب...»"),
        ephemeral=True)


@bot.tree.command(name="permissions", description="فحص صلاحيات البوت ورابط أقصى صلاحية")
async def permissions_cmd(interaction: discord.Interaction):
    if not interaction.guild:
        await interaction.response.send_message("داخل سيرفر بس 🙏", ephemeral=True); return
    me = interaction.guild.me
    granted = [name for name, value in me.guild_permissions if value]
    audit = feat.permission_audit(granted)
    pos = me.top_role.position
    fields = [("Administrator", "✅ عندي أقصى صلاحية" if audit["administrator"] else "❌ لا", True),
              ("موضع أعلى رول لي", str(pos), True)]
    if audit["missing"]:
        fields.append(("ناقصني", ", ".join(audit["missing"]), False))
    fields.append(("رابط أقصى صلاحية (Administrator)",
                   feat.invite_url(bot.user.id, administrator=True), False))
    await interaction.response.send_message(embed=bui.make_embed(
        "🛡️ صلاحياتي",
        "Administrator هي أقصى صلاحية يدعمها ديسكورد. الرابط تحت يعيد دعوتي بها — "
        "قرار صاحب السيرفر، وانتبه: صلاحية كاملة تعني ثقة كاملة بالبوت.",
        fields=fields), ephemeral=True)


@bot.tree.command(name="nickname", description="غيّر نكنيمك أو نكنيم عضو (إدارة)")
@app_commands.describe(name="النكنيم الجديد", member="العضو (اختياري، للإدارة)")
async def nickname_cmd(interaction: discord.Interaction, name: str,
                       member: discord.Member = None):
    target = member or interaction.user
    if target.id != interaction.user.id and not _is_guild_admin(interaction.user):
        await interaction.response.send_message("تغيير نكنيم غيرك للإدارة بس 🙏", ephemeral=True)
        return
    try:
        await target.edit(nick=name[:32])
        await interaction.response.send_message(embed=bui.success_embed(
            "تم", f"نكنيم {target.mention} صار **{name[:32]}**"))
    except discord.HTTPException:
        await interaction.response.send_message(embed=bui.error_embed(
            "ما قدرت", "غالبًا رتبته أعلى من رتبتي، ارفع رول البوت فوقه."), ephemeral=True)


@bot.tree.command(name="botprofile", description="عدّل بروفايل البوت نفسه (اسم/حالة/نكنيم)")
@app_commands.checks.has_permissions(manage_guild=True)
@app_commands.describe(nickname="نكنيم البوت بالسيرفر", status="حالة البوت",
                       avatar_url="رابط صورة جديدة للبوت")
async def botprofile_cmd(interaction: discord.Interaction, nickname: str = None,
                         status: str = None, avatar_url: str = None):
    done = []
    try:
        if nickname and interaction.guild:
            await interaction.guild.me.edit(nick=nickname[:32]); done.append("النكنيم")
        if status:
            await bot.change_presence(activity=discord.Game(name=status[:128]))
            done.append("الحالة")
        if avatar_url:
            import httpx as _httpx
            async with _httpx.AsyncClient(timeout=20) as client:
                resp = await client.get(avatar_url)
                resp.raise_for_status()
            await bot.user.edit(avatar=resp.content)
            done.append("الصورة")
    except Exception as error:
        await interaction.response.send_message(embed=bui.error_embed(
            "ما اكتمل", f"{type(error).__name__}: تغيير اسم/صورة البوت له حد معدل من ديسكورد."),
            ephemeral=True); return
    await interaction.response.send_message(embed=bui.success_embed(
        "بروفايلي", ("عدّلت: " + "، ".join(done)) if done else
        "عطني شي أعدّله: نكنيم/حالة/رابط صورة. ملاحظة: ما أقدر أعدّل بروفايل حسابك أنت، ديسكورد يمنع ذا على كل البوتات."),
        ephemeral=True)


# ------------------------------------------------------------- 5.1 voice music

async def handle_voice_request(guild, member, text_channel, req):
    """Shared natural/slash voice handling. Returns (text, embed, view)."""
    if not Config.MUSIC_ENABLED:
        return "الموسيقى مطفية من إعداداتي الحين 🙏", None, None
    if guild is None:
        return "الفويس يحتاج سيرفر، ما يشتغل بالخاص 🙏", None, None
    ok, reasons = music_mod.voice_available(Config.FFMPEG_PATH)
    if not ok and req.action != "diag":
        return ("ما أقدر أشغّل موسيقى الحين عشان الاستضافة ناقصها: "
                + "، ".join(reasons) + " 🙏"), None, None
    player = music_manager.player(guild.id)
    player.text_channel = text_channel
    vc = guild.voice_client

    if req.action == "diag":
        d = music_manager.diagnostics(guild)
        lines = [
            f"متصل بالفويس: {'✅ ' + d['channel'] if d['connected'] else '❌ لا'}",
            f"يشغّل الحين: {'✅' if d['playing'] else '❌'}"
            + (f" — {d['current']} ({d['elapsed']}ث/{d['duration']}ث)"
               if d["current"] else ""),
            f"موقوف مؤقتًا: {'✅' if d['paused'] else '❌'} | "
            f"الصوت: {d['volume']}% | بالقائمة: {d['queue']}",
            f"ffmpeg: {'✅ ' + d['ffmpeg_version'][:60] if d['ffmpeg_found'] else '❌ مو موجود'}",
            f"yt-dlp: {'✅' if d['yt_dlp'] else '❌'} | "
            f"PyNaCl: {'✅' if d['pynacl'] else '❌'} | "
            f"davey: {'✅' if d['davey'] else '❌'} | "
            f"opus: {'✅' if d['opus'] else '❌'}",
        ]
        lines.append(f"🎯 السبب الأرجح: {d['likely_cause']}")
        if d.get("resolve_error"):
            lines.append(
                f"آخر فشل استخراج: `{d['resolve_error'][:160]}`")
        if d["last_error"]:
            lines.append(f"آخر خطأ صوت باللوق: `{d['last_error'][:200]}`")
        if d.get("stages"):
            lines.append("آخر المراحل:\n" + "\n".join(
                f"• {st}" for st in d["stages"]))
        text = "🩺 تشخيص الصوت الحقيقي:\n" + "\n".join(lines)
        if d["connected"] and d["current"]:
            restarted = await music_manager.restart_current(guild)
            if restarted:
                text += ("\n🔄 أعدت تشغيل الأغنية الحالية من مصدر "
                         "جديد بصيغة ثانية — اسمع الحين وقول لي.")
        elif not d["connected"]:
            text += "\nقول «ادخل الفويس وشغل اغنية عشوائية» وأبدأ."
        return text, None, None

    if req.action in ("skip", "stop", "pause", "resume", "leave",
                      "queue", "nowplaying", "volume"):
        if req.action == "queue":
            return None, music_mod.queue_embed(player), None
        if req.action == "nowplaying":
            if player.current:
                return None, music_mod.now_playing_embed(player.current, player), \
                    music_mod.MusicControls(music_manager, guild.id)
            return "ما فيه شي يشتغل الحين 🎧 قول «شغل اغنية عشوائية».", None, None
        if req.action == "volume":
            level = music_manager.set_volume(guild, req.volume)
            return f"🔊 الصوت صار {level}%", None, None
        if not vc or not vc.is_connected():
            return "أنا مو بالفويس أصلًا 😄 قول «ادخل الفويس».", None, None
        if req.action == "skip":
            return ("⏭️ تخطيتها، اللي بعدها جاية" if music_manager.skip(guild)
                    else "ما فيه شي يشتغل الحين"), None, None
        if req.action == "stop":
            await music_manager.stop(guild)
            return "⏹️ وقفت الموسيقى وفضّيت القائمة", None, None
        if req.action == "pause":
            return ("⏸️ وقفتها مؤقتًا" if music_manager.pause(guild)
                    else "ما فيه شي شغال أوقفه"), None, None
        if req.action == "resume":
            return ("▶️ كمّلنا" if music_manager.resume(guild)
                    else "ما فيه شي موقوف أكمّله"), None, None
        if req.action == "leave":
            await music_manager.leave(guild)
            return "طلعت من الفويس 👋 نادني إذا بغيتني أرجع.", None, None

    # join / play family: pick the voice channel.
    member_channel = member.voice.channel if getattr(member, "voice", None) else None
    if vc and vc.is_connected() and not req.alone:
        channel = vc.channel
    elif member_channel is not None and not req.alone:
        channel = member_channel
    else:
        channel = music_manager.pick_alone_channel(guild)
    if channel is None:
        return "ما لقيت روم فويس أقدر أدخله 🙏 سوّ روم صوتي أول.", None, None
    if member_channel is None and not req.alone and req.action != "join" \
            and not (vc and vc.is_connected()):
        return ("ادخل روم فويس أول وأنا أجيك 🎧 أو قول "
                "«ادخل فويس لحالك وشغل اغنية عشوائية»."), None, None
    perms = channel.permissions_for(guild.me) if guild.me else None
    if perms and not (perms.connect and perms.speak):
        return f"ما عندي صلاحية أدخل/أتكلم في **{channel.name}** 🙏", None, None

    try:
        if req.action == "join":
            await music_manager.join(guild, channel)
            music_manager._schedule_idle(guild)
            return f"دخلت **{channel.name}** 🎧 قول «شغل اغنية عشوائية» أو اطلب أغنية.", None, None
        if req.action in ("join_random", "play_random") or not req.query:
            status, track = await music_manager.play_random(
                guild, channel, text_channel,
                requester=member.display_name)
        else:
            status, track = await music_manager.play_query(
                guild, channel, text_channel, req.query,
                requester=member.display_name)
    except Exception as error:
        logger.warning("Voice playback failed: %s", error)
        return "صار خطأ وأنا أحاول أشغّلها 🙏 جرّب ثاني أو أغنية ثانية.", None, None
    if status == "not_found" or track is None:
        return "ما لقيت الأغنية ذي 🙏 جرّب اسم ثاني أو رابط مباشر.", None, None
    if status == "queue_full":
        return "القائمة مليانة خلاص 😅 خلّص اللي فيها أول.", None, None
    if status == "queued":
        return (f"🎵 أضفتها للقائمة ({len(player.queue)}): **{track.title}**",
                None, None)
    return None, music_mod.now_playing_embed(track, player), \
        music_mod.MusicControls(music_manager, guild.id)


async def natural_voice_request(message, user_message):
    req = music_mod.detect_voice_request(user_message)
    if req is None:
        return False
    guild_id = message.guild.id if message.guild else 0
    async with message.channel.typing():
        text, embed, view = await handle_voice_request(
            message.guild, message.author, message.channel, req)
    if embed is not None:
        await message.reply(embed=embed, view=view, mention_author=False)
        save_exchange(guild_id, message.author.id, user_message,
                      "[موسيقى بالفويس]")
    else:
        await message.reply(text, mention_author=False)
        save_exchange(guild_id, message.author.id, user_message, text)
    await maybe_react(message, user_message, forced_emoji="🎧")
    return True


async def _voice_slash(interaction, req):
    await interaction.response.defer()
    text, embed, view = await handle_voice_request(
        interaction.guild, interaction.user, interaction.channel, req)
    if embed is not None:
        await interaction.followup.send(embed=embed, view=view)
    else:
        await interaction.followup.send(text)


@bot.tree.command(name="join", description="يدخل روم الفويس حقك")
async def join_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("join"))


@bot.tree.command(name="leave", description="يطلع من الفويس")
async def leave_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("leave"))


@bot.tree.command(name="play", description="يشغل أغنية بالاسم أو الرابط")
@app_commands.describe(query="اسم الأغنية أو رابطها")
async def play_cmd(interaction: discord.Interaction, query: str):
    await _voice_slash(interaction,
                       music_mod.VoiceRequest("play", query=query))


@bot.tree.command(name="random", description="يشغل أغنية عشوائية")
async def random_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("play_random"))


@bot.tree.command(name="skip", description="يتخطى الأغنية الحالية")
async def skip_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("skip"))


@bot.tree.command(name="stop", description="يوقف الموسيقى ويفضي القائمة")
async def stop_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("stop"))


@bot.tree.command(name="pause", description="إيقاف مؤقت")
async def pause_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("pause"))


@bot.tree.command(name="resume", description="يكمل التشغيل")
async def resume_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("resume"))


@bot.tree.command(name="queue", description="يعرض قائمة التشغيل")
async def queue_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("queue"))


@bot.tree.command(name="nowplaying", description="وش يشتغل الحين؟")
async def nowplaying_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("nowplaying"))


@bot.tree.command(name="volume", description="يضبط مستوى الصوت 0-100")
@app_commands.describe(level="مستوى الصوت من 0 الى 100")
async def volume_cmd(interaction: discord.Interaction,
                     level: app_commands.Range[int, 0, 100]):
    await _voice_slash(interaction,
                       music_mod.VoiceRequest("volume", volume=level))


@bot.tree.command(name="voicediag", description="تشخيص حالة الصوت والفويس الحقيقية")
async def voicediag_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("diag"))


@bot.tree.command(name="help", description="عرض أوامر Bloomy")
async def help_command(interaction: discord.Interaction):
    await interaction.response.send_message(
        embed=bui.help_embed("chat"), view=HelpView(), ephemeral=True)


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
    except Exception:
        logger.exception("app command error handler itself failed")


if __name__ == "__main__":
    logger.info("Starting Bloomy AI...")
    bot.run(Config.DISCORD_TOKEN, log_handler=None)
t=%s text=%r",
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


async def resolve_file_payload(req, guild_id, user_id, user_text):
    """(filename, content) for a file request, or (filename, '').

    Known content (last code in memory/history) is sent as-is; a topic
    request generates the file body with the model (content only).
    """
    history = recent_history(guild_id, user_id)
    content, hint = last_file_content.get((guild_id, user_id), ("", ""))
    if not content:
        content, hint = filesend.last_content(history)
    filename = req.filename or hint or "bloomy.txt"
    if content:
        return filename, content
    topic = (req.topic or "").strip()
    # Bare «عطني الملف» with nothing known: do not invent a file.
    if not topic or filesend.normalize(topic) in (
            "عطني الملف مو الرساله", "عطني الملف", "الملف", "كملف"):
        return filename, ""
    answer = await build_ai_response(
        guild_id, user_id,
        "المستخدم طلب ملفًا. اكتب محتوى الملف فقط، كاملًا وجاهزًا "
        f"للحفظ باسم {filename}، بدون أي شرح أو مقدمة أو وعد بالإرسال. "
        f"الطلب: {topic}",
        save_history=False,
    )
    _lang, code = filesend.extract_code(answer)
    return filename, (code or filesend.strip_file_claim(answer)).strip()


async def send_real_file(message, guild_id, user_id, user_text, req):
    """Send the requested file as a real attachment. True if handled."""
    filename, content = await resolve_file_payload(
        req, guild_id, user_id, user_text)
    if not content:
        reply = ("أبشر أرسله لك ملف فعليًا، بس وش محتواه؟ "
                 "اكتب لي الكود/النص أو اطلبه أول، وبعدها قول "
                 "«عطني الملف» وأرسله مرفقًا على طول 📎")
        await message.reply(reply, mention_author=False)
        save_exchange(guild_id, user_id, user_text, reply)
        return True
    file = discord.File(fp=io.BytesIO(content.encode("utf-8")),
                        filename=filename)
    caption = f"📎 تفضل، ذا الملف فعليًا: `{filename}`"
    sent = await message.reply(caption, file=file, mention_author=False)
    logger.info("File sent as attachment | filename=%s bytes=%d",
                filename, len(content.encode("utf-8")))
    brain.stats["files_sent"] = brain.stats.get("files_sent", 0) + 1
    last_file_content[(guild_id, user_id)] = (content, filename)
    save_exchange(guild_id, user_id, user_text,
                  f"[أرسلت ملف: {filename}]\n```\n{content[:1500]}\n```")
    await seed_feedback_reactions(sent)
    return True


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
    """Confirmation buttons for builder/destructive server actions.

    Only the original requester can confirm, by button OR by typing
    «نفذ»/«نعم» in the same channel (text fallback). 10-minute timeout;
    on expiry the message says how to re-request instead of silently
    losing the button.
    """

    def __init__(self, action, guild, requester, current_channel, original_text):
        super().__init__(timeout=CONFIRM_TIMEOUT_SECONDS)
        self.action = action
        self.guild = guild
        self.requester = requester
        self.current_channel = current_channel
        self.original_text = original_text
        self.message = None
        self.resolved = False
        if action.kind == "build_server":
            self.confirm.label = "✅ تنفيذ الكل"
        self.key = (
            guild.id if guild else 0,
            current_channel.id if current_channel else 0,
            requester.id,
        )
        pending_confirmations[self.key] = self

    def _unregister(self):
        if pending_confirmations.get(self.key) is self:
            pending_confirmations.pop(self.key, None)

    async def interaction_check(self, interaction):
        if interaction.user.id != self.requester.id:
            await interaction.response.send_message(
                "التأكيد لصاحب الطلب فقط.", ephemeral=True
            )
            return False
        return True

    async def execute_once(self):
        """Run the action exactly once; returns result message or None."""
        if self.resolved:
            return None
        self.resolved = True
        self._unregister()
        result = await run_server_action(
            self.action, self.guild, self.requester,
            current_channel=self.current_channel, confirmed=True,
        )
        save_exchange(
            self.guild.id, self.requester.id, self.original_text, result.message
        )
        self.stop()
        return result.message

    async def cancel_once(self):
        if self.resolved:
            return None
        self.resolved = True
        self._unregister()
        save_exchange(
            self.guild.id, self.requester.id, self.original_text,
            "تم إلغاء إجراء إدارة السيرفر.",
        )
        self.stop()
        return "❌ تم الإلغاء، ما نفّذت شي."

    @discord.ui.button(label="✅ تنفيذ", style=discord.ButtonStyle.danger)
    async def confirm(self, interaction, button):
        await interaction.response.defer()
        message = await self.execute_once()
        if message is not None:
            await interaction.edit_original_response(content=message, view=None)

    @discord.ui.button(label="❌ إلغاء", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction, button):
        message = await self.cancel_once()
        if message is not None:
            await interaction.response.edit_message(content=message, view=None)

    async def on_timeout(self):
        self._unregister()
        if self.resolved or self.message is None:
            return
        self.resolved = True
        try:
            await self.message.edit(
                content=(
                    "⌛ انتهت مهلة التأكيد (10 دقائق)، ما نفّذت شي.\n"
                    f"إذا لسى تبغاه، اكتب ثاني: «{self.original_text}» "
                    "وبيطلع لك زر التأكيد من جديد."
                ),
                view=None,
            )
        except discord.HTTPException:
            pass


def confirmation_footer(action):
    label = "✅ تنفيذ الكل" if action.kind == "build_server" else "✅ تنفيذ"
    return (f"\nاضغط {label} أو ❌ إلغاء، أو اكتب «نفذ» هنا "
            "(عندك 10 دقائق).")


async def send_server_confirmation(message, action, guild, requester,
                                   current_channel, original_text, text):
    """Send a plan/confirmation with the view ALWAYS attached.

    Long text is chunked and the buttons ride on the LAST chunk, so the
    ✅ button can never be lost to the 2000-char limit.
    """
    view = ServerConfirmView(action, guild, requester, current_channel,
                             original_text)
    sent = await send_channel_reply(
        message, text + confirmation_footer(action), view=view
    )
    view.message = sent
    return sent


async def send_server_confirmation_interaction(interaction, action, text,
                                               original_text):
    view = ServerConfirmView(
        action, interaction.guild, interaction.user,
        interaction.channel, original_text,
    )
    sent = None
    chunks = chunk_text(text + confirmation_footer(action))
    for index, part in enumerate(chunks):
        sent = await interaction.followup.send(
            part, view=view if index == len(chunks) - 1 else None, wait=True,
        )
    view.message = sent
    return sent


async def handle_text_confirmation(message, user_text):
    """Typed «نفذ»/«لا» resolving a pending confirmation. True if handled."""
    decision = parse_text_confirmation(user_text)
    if decision is None:
        return False
    key = (
        message.guild.id if message.guild else 0,
        message.channel.id,
        message.author.id,
    )
    view = pending_confirmations.get(key)
    if view is None:
        return False
    async with message.channel.typing():
        result_text = await (view.execute_once() if decision
                             else view.cancel_once())
    if result_text is None:
        return True
    sent = await send_channel_reply(message, result_text)
    # Remove the now-dead buttons from the plan message too.
    if view.message is not None:
        try:
            await view.message.edit(view=None)
        except discord.HTTPException:
            pass
    await maybe_react(message, user_text,
                      forced_emoji="🛡️" if decision else "❌")
    return True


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
        await send_server_confirmation(
            message, action, message.guild, message.author,
            message.channel, user_text, correction + "\n\n" + result.message,
        )
    else:
        text = correction + "\n\n" + result.message
        await send_channel_reply(message, text)
        save_exchange(guild_id, message.author.id, user_text, text)


async def process_ai_message(message, user_message):
    guild_id = message.guild.id if message.guild else 0
    # Typed confirmation for a pending plan («نفذ» / «لا») — before
    # cooldown/AI so the fallback always works.
    if await handle_text_confirmation(message, user_message):
        return
    # Server awareness («وش تقدر تشوف بالسيرفر؟») from real guild data,
    # deterministic — never the LLM guessing/nonsense.
    info_kind = detect_server_info_request(user_message)
    if info_kind:
        reply = format_server_info(message.guild, info_kind)
        await send_channel_reply(message, reply)
        save_exchange(guild_id, message.author.id, user_message, reply)
        await maybe_react(message, user_message, forced_emoji="👀")
        return
    # 5.3 real file sending («عطني الملف مو الرسالة») and «تمام» after
    # an unfulfilled file promise — deterministic, before the model.
    _history = recent_history(guild_id, message.author.id)
    file_req = filesend.detect_file_request(user_message, _history) or \
        filesend.affirmation_file_request(user_message, _history)
    if file_req is not None:
        async with message.channel.typing():
            await send_real_file(message, guild_id, message.author.id,
                                 user_message, file_req)
        await maybe_react(message, user_message, forced_emoji="📎")
        return
    if await natural_voice_request(message, user_message):
        return
    if await natural_feature_request(message, user_message):
        return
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
    wait = cooldown_wait(message.author.id)
    if wait > 0:
        await message.reply(
            f"هدّي شوي 😄 انتظر {wait:.0f} ثواني قبل الطلب الجاي.",
            mention_author=False,
        )
        return
    if not user_inflight.try_acquire(message.author.id):
        await message.reply(
            "عندك طلبات كثيرة شغالة عندي الحين 😄 خلّص واحد منها وارجع لي.",
            mention_author=False,
        )
        return
    loading = None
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
                await send_server_confirmation(
                    message, server_action, message.guild,
                    message.author, message.channel, user_message,
                    result.message,
                )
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
                if prior.content.strip() or prior.attachments:
                    body = prior.content[:500] or "[مرفق صورة]"
                    speaker = ("Bloomy (أنت)" if bot.user
                               and prior.author.id == bot.user.id
                               else prior.author.display_name)
                    group_lines.append(f"{speaker}: {body}")
                    if not prior.author.bot:
                        active_speakers.add(prior.author.id)
            group_lines.reverse()
        prompt = user_message or ("حلّل الصورة المرفقة ووصف محتواها." if images else "مرحباً!")
        prompt = format_group_prompt(
            group_lines, message.author.display_name, prompt
        )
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
        # 5.3 claim guard: a promise/claim of sending a file with no
        # attachment becomes a REAL file send, never a bare promise.
        if filesend.claims_file_send(answer):
            logger.warning(
                "Fake file-send claim intercepted | user_text=%r",
                str(user_message)[:120])
            brain.stats["fake_file_claims_blocked"] = (
                brain.stats.get("fake_file_claims_blocked", 0) + 1)
            _lang, _code = filesend.extract_code(answer)
            if _code.strip():
                last_file_content[(guild_id, message.author.id)] = (
                    _code, filesend.LANG_EXT.get(_lang, "bloomy.txt"))
            req = filesend.FileRequest(
                filename=filesend.infer_filename(
                    user_message, _history, answer),
                topic=user_message, reason="claim guard")
            await send_real_file(message, guild_id, message.author.id,
                                 user_message, req)
            await maybe_react(message, user_message, forced_emoji="📎")
            return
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
        user_inflight.release(message.author.id)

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
            if claims_server_execution(answer):
                guild_obj = bot.get_guild(self.guild_id) if self.guild_id else None
                if guild_obj is not None and Config.SERVER_MANAGEMENT:
                    action = parse_server_action("اصنع كل شي")
                    result = await run_server_action(
                        action, guild_obj, interaction.user,
                        current_channel=interaction.channel,
                    )
                    if result.status == "confirm_needed":
                        view = ServerConfirmView(
                            action, guild_obj, interaction.user,
                            interaction.channel, self.original_prompt,
                        )
                        text = (guard_server_claim(answer) + "\n\n"
                                + result.message
                                + confirmation_footer(action))
                        chunks = chunk_text(text)
                        await interaction.message.edit(
                            content=chunks[0],
                            view=view if len(chunks) == 1 else None,
                        )
                        sent = interaction.message
                        for extra in chunks[1:]:
                            sent = await interaction.followup.send(
                                extra,
                                view=view if extra is chunks[-1] else None,
                                wait=True,
                            )
                        view.message = sent
                        return
                answer = guard_server_claim(answer)
                chunks = chunk_text(answer)
                await interaction.message.edit(content=chunks[0], view=self)
                for extra in chunks[1:]:
                    await interaction.followup.send(extra)
                return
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

    @discord.ui.button(label="نكتة", style=discord.ButtonStyle.secondary, emoji="😂")
    async def quick_joke(self, interaction, button):
        await interaction.response.send_message(feat.fun_result("joke"))

    @discord.ui.button(label="شخصياتي", style=discord.ButtonStyle.secondary, emoji="🎭")
    async def edit_personality(self, interaction, button):
        await interaction.response.send_message("افتح `/personalities` لتغيير شخصيتك. الشخصيات المشتركة لا يمكن تعديلها من هذا الزر.", ephemeral=True)


class BloomyBot(commands.Bot):
    async def setup_hook(self):
        start_background_tasks()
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
music_manager = music_mod.MusicManager(
    bot,
    idle_seconds=Config.MUSIC_IDLE_SECONDS,
    default_volume=max(0, min(100, Config.MUSIC_DEFAULT_VOLUME)) / 100,
    max_queue=Config.MUSIC_MAX_QUEUE,
    ffmpeg_path=Config.FFMPEG_PATH,
)


@bot.event
async def on_ready():
    logger.info(
        "%s online | version=%s | user_id=%s | servers=%s | model=%s | "
        "auto_image=%s auto_search=%s server_mgmt=%s reactions=%s "
        "feedback=%s image_model=%s voice_available=%s "
        "file_send=True voice_diag=True ffmpeg=%s "
        "models_available=%s models_gateway_paid=%s",
        Config.BOT_NAME, BLOOMY_VERSION,
        bot.user.id if bot.user else "unknown",
        len(bot.guilds),
        brain.get_model_name(),
        Config.AUTO_IMAGE, Config.AUTO_SEARCH, Config.SERVER_MANAGEMENT,
        Config.REACTIONS_ENABLED, Config.FEEDBACK_REACTIONS,
        Config.CF_IMAGE_MODEL,
        music_mod.voice_available(Config.FFMPEG_PATH)[0],
        "found" if music_mod.ffmpeg_probe(Config.FFMPEG_PATH)[0]
        else "missing",
        brain.available_model_count(),
        brain.gateway_model_count(),
    )
    _ff_found, _ff_version = music_mod.ffmpeg_probe(Config.FFMPEG_PATH)
    logger.info("ffmpeg probe | found=%s version=%r opus=%s",
                _ff_found, _ff_version, music_mod.opus_loaded())
    _vok, _vreasons = music_mod.voice_available(Config.FFMPEG_PATH)
    if not _vok:
        logger.warning(
            "Voice/music unavailable: %s | To enable on Wispbyte set panel "
            "variable PY_PACKAGES=yt-dlp==2026.12.12 PyNaCl==1.6.2 "
            "davey==0.2.1 then restart once. Core bot works without it.",
            "; ".join(_vreasons),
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
        if await feature_message_hooks(message):
            return
        # A typed «نفذ» for a pending plan works without mentioning Bloomy.
        plain = re.sub(rf"<@!?{bot.user.id}>", "", message.content).strip()
        if parse_text_confirmation(plain) is not None and (
                message.guild.id, message.channel.id, message.author.id
        ) in pending_confirmations:
            await handle_text_confirmation(message, plain)
            return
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
        # 5.2: each member gets their own task — answered in parallel,
        # nobody waits in a queue behind another member.
        task = asyncio.create_task(process_ai_message(message, user_text))
        chat_tasks.add(task)
        task.add_done_callback(chat_tasks.discard)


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
        await send_server_confirmation_interaction(
            interaction, action, correction + "\n\n" + result.message,
            user_text,
        )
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
    info_kind = detect_server_info_request(message)
    if info_kind:
        reply = format_server_info(interaction.guild, info_kind)
        sent = None
        for part in chunk_text(reply):
            sent = await interaction.followup.send(part, wait=True)
        save_exchange(guild_id, user_id, message, reply)
        return
    wait = cooldown_wait(user_id)
    if wait > 0:
        await interaction.followup.send(
            f"انتظر {wait:.0f} ثواني قبل الطلب الجاي.", ephemeral=True
        )
        return
    if not user_inflight.try_acquire(user_id):
        await interaction.followup.send(
            "عندك طلبات كثيرة شغالة عندي الحين 😄 خلّص واحد منها وارجع لي.",
            ephemeral=True,
        )
        return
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
                await send_server_confirmation_interaction(
                    interaction, server_action, result.message, message,
                )
            else:
                await interaction.followup.send(result.message)
                save_exchange(guild_id, user_id, message, result.message)
            return
        # 5.3 real file sending inside /chat too.
        _hist = recent_history(guild_id, user_id)
        file_req = filesend.detect_file_request(message, _hist) or \
            filesend.affirmation_file_request(message, _hist)
        if file_req is not None:
            filename, content = await resolve_file_payload(
                file_req, guild_id, user_id, message)
            if content:
                file = discord.File(
                    fp=io.BytesIO(content.encode("utf-8")),
                    filename=filename)
                sent = await interaction.followup.send(
                    f"📎 تفضل، ذا الملف فعليًا: `{filename}`",
                    file=file, wait=True)
                brain.stats["files_sent"] = (
                    brain.stats.get("files_sent", 0) + 1)
                last_file_content[(guild_id, user_id)] = (content, filename)
                save_exchange(guild_id, user_id, message,
                              f"[أرسلت ملف: {filename}]")
                await seed_feedback_reactions(sent)
            else:
                await interaction.followup.send(
                    "أبشر أرسله ملف فعليًا، بس وش محتواه؟ اكتب الكود/النص "
                    "أو اطلبه أول وبعدها قول «عطني الملف» 📎")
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
        user_inflight.release(user_id)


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
        color=bui.BRAND,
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
        color=bui.BRAND,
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
        color=bui.BRAND,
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
        color=bui.BRAND,
    )
    await interaction.response.send_message(embed=embed, ephemeral=True)



class ModelSelectView(discord.ui.View):
    """Admin-only runtime switch of the guild's text model (all CF)."""

    def __init__(self, guild_id, current_model):
        super().__init__(timeout=180)
        self.guild_id = guild_id
        options = []
        for entry in MODEL_CATALOG:
            label = entry.get("label") or entry["id"].split("/")[-1]
            label = label[:90]
            if entry.get("gateway"):
                label += " 🌐💳"
            elif entry["paid"]:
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
        if entry.get("gateway"):
            warning = (
                "\n🌐 ذا نموذج شريك عبر Cloudflare AI Gateway: يشتغل "
                "بحساب Cloudflare نفسه بدون مفتاح خارجي، لكنه يحتاج "
                "رصيد AI Gateway (مو Neurons المجانية). إذا ما فيه "
                "رصيد بيرجع البوت تلقائيًا للنموذج الأساسي وينبّهك.")
        elif entry["paid"]:
            warning = (
                "\n⚠️ هذا النموذج يحتاج خطة Workers Paid؛ إذا حسابك "
                "مجاني بيرجع البوت تلقائياً للاحتياطي المجاني.")
        else:
            warning = ""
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


@bot.tree.command(name="models", description="كل النماذج عبر Cloudflare وتبديل نموذج السيرفر")
async def models_command(interaction: discord.Interaction):
    guild_id = interaction.guild_id or 0
    current = ""
    if guild_id:
        current = get_guild_setting(guild_id, "cf_text_model", "") or ""
    active = current if catalog_entry(current) else Config.CF_MODEL

    def _lines(entries):
        out = []
        for entry in entries:
            mark = "✅ " if entry["id"] == active else "• "
            vision = " 👁️" if entry["vision"] else ""
            out.append(f"{mark}**{entry.get('label', entry['id'])}** "
                       f"`{entry['id']}`{vision}")
        return "\n".join(out)

    free_cf = [e for e in CF_MODEL_CATALOG if not e["paid"]]
    paid_cf = [e for e in CF_MODEL_CATALOG if e["paid"]]
    embed = discord.Embed(
        title="☁️ نماذج Bloomy — كلها عبر Cloudflare",
        description=(
            f"النموذج الحالي لهذا السيرفر: `{active}`\n"
            f"متاح فعليًا بدون دفع إضافي: {brain.available_model_count()} "
            f"نموذج | نماذج Gateway: {brain.gateway_model_count()}\n\n"
            "**🆓 Workers AI — ضمن الحد المجاني (10,000 Neurons يوميًا):**\n"
            + _lines(free_cf)
            + "\n\n**💳 Workers Paid فقط:**\n" + _lines(paid_cf)
            + "\n\n**🌐 Google عبر AI Gateway (يحتاج رصيد Gateway):**\n"
            + _lines(GOOGLE_MODEL_CATALOG)
            + "\n\n**🌐 OpenAI عبر AI Gateway (يحتاج رصيد Gateway):**\n"
            + _lines(OPENAI_MODEL_CATALOG)
            + "\n\nنماذج Gateway تشتغل بحساب Cloudflare نفسه بدون "
              "مفاتيح خارجية، لكنها مدفوعة برصيد Gateway؛ بدون رصيد "
              "يرجع البوت للنموذج الأساسي وينبّهك بصدق."
        )[:4000],
        color=bui.BRAND,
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
    embed = discord.Embed(title="📊 إحصائيات Bloomy AI", color=bui.BRAND)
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



# ======================================================================
# BloomyAI 5.0 features: check-ins, reminders, welcome, XP, fun,
# utility, automod-lite, user facts, giveaways, polls, permissions,
# bot profile / nicknames. Logic in core/features.py, embeds in core/ui.py.
# ======================================================================

import datetime as _dt

_recent_by_author = {}


def _guild_bool(guild_id, key, default):
    raw = get_guild_setting(guild_id, key, "")
    if raw == "":
        return default
    return str(raw).lower() in ("1", "true", "yes", "on")


def _is_guild_admin(member):
    perms = getattr(member, "guild_permissions", None)
    return bool(perms and (perms.administrator or perms.manage_guild))


async def feature_message_hooks(message):
    """Automod + XP + facts + owner-activity. True = message consumed."""
    guild = message.guild
    if guild.owner_id == message.author.id:
        owner_last_active[guild.id] = time.time()
    # Automod lite (off by default, owner/admins whitelisted).
    if (_guild_bool(guild.id, "automod", Config.AUTOMOD_DEFAULT)
            and message.author.id != guild.owner_id
            and not _is_guild_admin(message.author)):
        key = (guild.id, message.author.id)
        recent = _recent_by_author.get(key, [])
        reason = feat.automod_check(message.content, recent)
        _recent_by_author[key] = (recent + [message.content])[-5:]
        if reason:
            try:
                await message.delete()
            except discord.HTTPException:
                pass
            warn = {"invite": "روابط الدعوات ممنوعة هنا 🚫",
                    "caps": "هدّي الكابس شوي 😄",
                    "spam": "لا تكرر نفس الرسالة 🙏",
                    "links": "روابط كثيرة مرة وحدة 🚫"}[reason]
            try:
                await message.channel.send(f"{message.author.mention} {warn}",
                                           delete_after=8)
            except discord.HTTPException:
                pass
            brain.stats["automod_actions"] = brain.stats.get("automod_actions", 0) + 1
            return True
    # User facts («اسمي/احب/اكره») — silent learning.
    if Config.FACTS_ENABLED and message.content:
        for fact in feat.extract_facts(message.content):
            store.add_fact(guild.id, message.author.id, fact)
    # XP / leveling.
    if Config.XP_ENABLED and message.content.strip():
        result = store.award_xp(guild.id, message.author.id,
                                Config.XP_PER_MESSAGE, Config.XP_COOLDOWN_SECONDS)
        if result and result["leveled_up"] and result["level"] > 0:
            try:
                await message.channel.send(embed=bui.make_embed(
                    "🎉 مستوى جديد!",
                    f"{message.author.mention} وصل مستوى **{result['level']}** 🏆"))
            except discord.HTTPException:
                pass
    return False


@bot.event
async def on_member_join(member):
    guild = member.guild
    if not (Config.WELCOME_ENABLED and _guild_bool(guild.id, "welcome", True)):
        return
    channel_id = get_guild_setting(guild.id, "welcome_channel", "")
    channel = guild.get_channel(int(channel_id)) if str(channel_id).isdigit() else None
    if channel is None:
        channel = guild.system_channel or next(
            (c for c in guild.text_channels
             if c.permissions_for(guild.me).send_messages), None)
    if channel is not None:
        text = get_guild_setting(guild.id, "welcome_text", "") or None
        try:
            await channel.send(
                content=member.mention,
                embed=bui.welcome_embed(member.display_name, guild.name, text,
                                        member.display_avatar.url))
        except discord.HTTPException:
            pass
    role_id = get_guild_setting(guild.id, "welcome_role", "")
    if str(role_id).isdigit():
        role = guild.get_role(int(role_id))
        if role is not None:
            try:
                await member.add_roles(role, reason="Bloomy welcome auto-role")
            except discord.HTTPException:
                pass


def _checkin_channel(guild):
    cid = get_guild_setting(guild.id, "checkin_channel", "")
    if str(cid).isdigit():
        ch = guild.get_channel(int(cid))
        if ch is not None:
            return ch
    bot_channel = memory.get_bot_channel(guild.id)
    if bot_channel:
        ch = guild.get_channel(bot_channel)
        if ch is not None:
            return ch
    return guild.system_channel or next(
        (c for c in guild.text_channels
         if c.permissions_for(guild.me).send_messages), None)


async def send_checkin(guild, manual=False):
    owner = guild.owner
    channel = _checkin_channel(guild)
    if owner is None or channel is None:
        return False
    state = store.checkin_state(guild.id)
    text = feat.pick_checkin(state["recent"])
    if Config.CHECKIN_LLM and not manual:
        try:
            text = await brain.generate(
                message="اكتب رسالة قصيرة مرحة بالعامية السعودية تسأل فيها صاحب "
                        "السيرفر عن حاله ويومه، سطر واحد بس، بدون منشن.",
                history=[], bot_name=Config.BOT_NAME)
        except Exception:
            pass
    try:
        await channel.send(f"{owner.mention} {text}")
    except discord.HTTPException:
        return False
    now = time.time()
    day = _dt.datetime.now(feat.RIYADH).strftime("%Y-%m-%d")
    count = state["count"] + 1 if state["day"] == day else 1
    store.save_checkin(
        guild.id, now, day, count, state["recent"] + [text],
        now + feat.next_checkin_delay(Config.CHECKIN_MIN_HOURS,
                                      Config.CHECKIN_MAX_HOURS))
    brain.stats["checkins"] = brain.stats.get("checkins", 0) + 1
    return True


async def _reminder_loop():
    await bot.wait_until_ready()
    while not bot.is_closed():
        try:
            for r in store.due_reminders(time.time()):
                channel = bot.get_channel(r["channel_id"])
                if channel is not None:
                    try:
                        await channel.send(
                            f"⏰ <@{r['user_id']}> تذكير: **{r['text']}**")
                    except discord.HTTPException:
                        pass
        except Exception:
            logger.exception("reminder loop")
        await asyncio.sleep(30)


async def _checkin_loop():
    await bot.wait_until_ready()
    while not bot.is_closed():
        try:
            now = time.time()
            now_dt = _dt.datetime.now(feat.RIYADH)
            for guild in list(bot.guilds):
                enabled = (Config.CHECKIN_ENABLED
                           and _guild_bool(guild.id, "checkin", True))
                state = store.checkin_state(guild.id)
                if not state["next_at"]:
                    store.save_checkin(
                        guild.id, state["last_at"], state["day"], state["count"],
                        state["recent"],
                        now + feat.next_checkin_delay(Config.CHECKIN_MIN_HOURS,
                                                      Config.CHECKIN_MAX_HOURS))
                    continue
                due, _why = feat.checkin_due(
                    state, now, now_dt, owner_last_active.get(guild.id),
                    enabled=enabled, quiet_start=Config.CHECKIN_QUIET_START,
                    quiet_end=Config.CHECKIN_QUIET_END,
                    cap=Config.CHECKIN_DAILY_CAP)
                if due:
                    await send_checkin(guild)
        except Exception:
            logger.exception("checkin loop")
        await asyncio.sleep(60)


async def _giveaway_loop():
    await bot.wait_until_ready()
    while not bot.is_closed():
        try:
            for g in store.due_giveaways(time.time()):
                channel = bot.get_channel(g["channel_id"])
                winner = feat.pick_winner(g["entries"])
                if channel is None:
                    continue
                if winner:
                    text = (f"🎉 انتهى السحب على **{g['prize']}**! "
                            f"الفائز: <@{winner}> مبروك 🏆")
                else:
                    text = f"🎁 انتهى السحب على **{g['prize']}** بدون مشاركين 😅"
                try:
                    await channel.send(text)
                    if g["message_id"]:
                        msg = await channel.fetch_message(g["message_id"])
                        await msg.edit(embed=bui.make_embed("🎁 انتهى السحب", text),
                                       view=None)
                except discord.HTTPException:
                    pass
        except Exception:
            logger.exception("giveaway loop")
        await asyncio.sleep(30)


def start_background_tasks():
    for coro in (_reminder_loop, _checkin_loop, _giveaway_loop):
        bot.loop.create_task(coro())


async def natural_feature_request(message, user_message):
    """Check-in control / reminders / fun / nickname by natural language."""
    guild_id = message.guild.id if message.guild else 0
    # Nickname («غير نكنيمي الى...» / «غير اسمك الى...»)
    nick = feat.detect_nickname_request(user_message)
    if nick and message.guild:
        kind, name = nick
        try:
            if kind == "self":
                await message.author.edit(nick=name)
                reply = f"تم يا وحش، نكنيمك صار **{name}** 😎"
            else:
                if not (message.author.id == message.guild.owner_id
                        or _is_guild_admin(message.author)):
                    reply = "تغيير اسمي للإدارة بس 🙏"
                else:
                    await message.guild.me.edit(nick=name)
                    reply = f"تم! اسمي بالسيرفر صار **{name}** 🌸"
        except discord.HTTPException:
            reply = "ما قدرت أغيّره، غالبًا التسلسل الهرمي للرتب يمنعني 🙏"
        await message.reply(reply, mention_author=False)
        save_exchange(guild_id, message.author.id, user_message, reply)
        return True
    # Check-in control (owner-focused).
    ctrl = feat.detect_checkin_control(user_message)
    if ctrl and message.guild:
        if message.author.id != message.guild.owner_id and not _is_guild_admin(message.author):
            reply = "التحكم بالمنشنات لصاحب السيرفر والإدارة بس 🙏"
        elif ctrl == "now":
            ok = await send_checkin(message.guild, manual=True)
            reply = "تم، منشنتك وسألت عنك 👋" if ok else "ما لقيت روم أمنشنك فيه 🙏"
        elif ctrl == "off":
            set_guild_setting(guild_id, "checkin", "false")
            reply = "تمام، وقفت المنشنات والسؤال عنك 🤐 قل «اسأل عني كل شوي» إذا بغيتها ترجع."
        elif ctrl == "on":
            set_guild_setting(guild_id, "checkin", "true")
            reply = "أبشر! بأمنشنك وأسأل عنك من وقت لوقت 👋"
        else:
            state = store.checkin_state(guild_id)
            on = _guild_bool(guild_id, "checkin", True) and Config.CHECKIN_ENABLED
            reply = (f"المنشنات: {'شغالة ✅' if on else 'مطفية ❌'} | "
                     f"اليوم: {state['count']}/{Config.CHECKIN_DAILY_CAP} | "
                     f"هدوء ليلي {Config.CHECKIN_QUIET_START}:00–{Config.CHECKIN_QUIET_END}:00")
        await message.reply(reply, mention_author=False)
        save_exchange(guild_id, message.author.id, user_message, reply)
        return True
    # Reminders.
    if Config.REMINDERS_ENABLED:
        parsed = feat.parse_reminder(user_message)
        if parsed:
            due, what = parsed
            store.add_reminder(guild_id, message.channel.id,
                               message.author.id, what, due)
            when = _dt.datetime.fromtimestamp(due, feat.RIYADH).strftime("%Y-%m-%d %H:%M")
            reply = f"⏰ تم! بأذكرك بـ**{what}** الساعة {when} (بتوقيت السعودية)."
            await message.reply(reply, mention_author=False)
            save_exchange(guild_id, message.author.id, user_message, reply)
            return True
    # Fun.
    kind = feat.detect_fun(user_message)
    if kind:
        reply = feat.fun_result(kind)
        await message.reply(reply, mention_author=False)
        save_exchange(guild_id, message.author.id, user_message, reply)
        await maybe_react(message, user_message, forced_emoji="🎲")
        return True
    return False


# ------------------------------------------------------------- poll/giveaway views

class PollView(discord.ui.View):
    def __init__(self, question, options):
        super().__init__(timeout=86400)
        self.question, self.options = question, options
        self.votes = [0] * len(options)
        self.voters = {}
        for i, opt in enumerate(options):
            btn = discord.ui.Button(label=opt[:80], style=discord.ButtonStyle.primary)

            async def cb(interaction, i=i):
                prev = self.voters.get(interaction.user.id)
                if prev == i:
                    await interaction.response.send_message("صوتك مسجل أصلًا 👍", ephemeral=True)
                    return
                if prev is not None:
                    self.votes[prev] -= 1
                self.votes[i] += 1
                self.voters[interaction.user.id] = i
                await interaction.response.edit_message(
                    embed=bui.poll_embed(self.question, self.options, self.votes), view=self)
            btn.callback = cb
            self.add_item(btn)


class GiveawayView(discord.ui.View):
    def __init__(self, giveaway_id):
        super().__init__(timeout=None)
        self.giveaway_id = giveaway_id

    @discord.ui.button(label="🎉 شارك", style=discord.ButtonStyle.success,
                       custom_id="bloomy_giveaway_join")
    async def join(self, interaction, button):
        result = store.enter_giveaway(self.giveaway_id, interaction.user.id)
        if result is None:
            msg = "السحب انتهى خلاص 🎁"
        elif result:
            msg = "تم دخولك السحب، بالتوفيق 🍀"
        else:
            msg = "أنت داخل أصلًا 👍"
        await interaction.response.send_message(msg, ephemeral=True)


class HelpView(discord.ui.View):
    def __init__(self):
        super().__init__(timeout=600)
        select = discord.ui.Select(placeholder="اختر قسم المساعدة",
                                   options=bui.help_menu_options())

        async def cb(interaction):
            await interaction.response.edit_message(
                embed=bui.help_embed(select.values[0]), view=self)
        select.callback = cb
        self.add_item(select)


class PagerView(discord.ui.View):
    def __init__(self, title, lines, per_page=10):
        super().__init__(timeout=600)
        self.title, self.lines, self.per_page, self.page = title, lines, per_page, 0

    def embed(self):
        items, page, pages = bui.paginate(self.lines, self.page, self.per_page)
        self.page = page
        return bui.make_embed(self.title, "\n".join(items) or "—",
                              footer=f"{bui.FOOTER} | صفحة {page+1}/{pages}")

    @discord.ui.button(label="◀ السابق", style=discord.ButtonStyle.secondary)
    async def prev(self, interaction, button):
        self.page -= 1
        await interaction.response.edit_message(embed=self.embed(), view=self)

    @discord.ui.button(label="التالي ▶", style=discord.ButtonStyle.secondary)
    async def nxt(self, interaction, button):
        self.page += 1
        await interaction.response.edit_message(embed=self.embed(), view=self)


# ------------------------------------------------------------- 5.0 commands

@bot.tree.command(name="checkin", description="التحكم بمنشنات السؤال عن صاحب السيرفر")
@app_commands.choices(action=[
    app_commands.Choice(name="الحالة", value="status"),
    app_commands.Choice(name="تشغيل", value="on"),
    app_commands.Choice(name="إيقاف", value="off"),
    app_commands.Choice(name="منشني الحين", value="now")])
async def checkin_cmd(interaction: discord.Interaction, action: app_commands.Choice[str]):
    if not interaction.guild:
        await interaction.response.send_message("داخل سيرفر بس 🙏", ephemeral=True); return
    if action.value in ("on", "off", "now") and not (
            interaction.user.id == interaction.guild.owner_id or _is_guild_admin(interaction.user)):
        await interaction.response.send_message("لصاحب السيرفر والإدارة بس 🙏", ephemeral=True); return
    if action.value == "on":
        set_guild_setting(interaction.guild_id, "checkin", "true")
        text = "أبشر! المنشنات والسؤال عنك شغالة 👋"
    elif action.value == "off":
        set_guild_setting(interaction.guild_id, "checkin", "false")
        text = "تمام، وقفتها 🤐"
    elif action.value == "now":
        ok = await send_checkin(interaction.guild, manual=True)
        text = "تم، منشنتك وسألت عنك 👋" if ok else "ما لقيت روم مناسب 🙏"
    else:
        state = store.checkin_state(interaction.guild_id)
        on = _guild_bool(interaction.guild_id, "checkin", True) and Config.CHECKIN_ENABLED
        text = (f"الحالة: {'شغالة ✅' if on else 'مطفية ❌'}\n"
                f"اليوم: {state['count']}/{Config.CHECKIN_DAILY_CAP}\n"
                f"كل {Config.CHECKIN_MIN_HOURS:g}–{Config.CHECKIN_MAX_HOURS:g} ساعات تقريبًا، "
                f"هدوء {Config.CHECKIN_QUIET_START}:00–{Config.CHECKIN_QUIET_END}:00 بتوقيت السعودية")
    await interaction.response.send_message(
        embed=bui.make_embed("👋 السؤال عنك", text), ephemeral=True)


@bot.tree.command(name="remind", description="تذكير بعد مدة (مثال: 10m / ساعة / بكرة الساعة 5)")
@app_commands.describe(when="متى؟ مثال: 10m أو ساعة أو بكرة الساعة 5", text="نص التذكير")
async def remind_cmd(interaction: discord.Interaction, when: str, text: str):
    parsed = feat.parse_reminder(f"ذكرني {when} {text}") or (
        (time.time() + feat.parse_duration(when), text) if feat.parse_duration(when) else None)
    if not parsed:
        await interaction.response.send_message(
            embed=bui.error_embed("ما فهمت الوقت", "جرّب: `10m` أو `ساعة` أو `بكرة الساعة 5`"),
            ephemeral=True); return
    due, what = parsed
    store.add_reminder(interaction.guild_id or 0, interaction.channel_id,
                       interaction.user.id, what, due)
    when_txt = _dt.datetime.fromtimestamp(due, feat.RIYADH).strftime("%Y-%m-%d %H:%M")
    await interaction.response.send_message(
        embed=bui.success_embed("تم التذكير", f"⏰ **{what}** — {when_txt} (السعودية)"),
        ephemeral=True)


@bot.tree.command(name="welcome", description="إعداد رسالة الترحيب بالأعضاء الجدد")
@app_commands.checks.has_permissions(manage_guild=True)
@app_commands.choices(action=[
    app_commands.Choice(name="إعداد", value="setup"),
    app_commands.Choice(name="إيقاف", value="off"),
    app_commands.Choice(name="تشغيل", value="on")])
@app_commands.describe(channel="روم الترحيب", text="نص الترحيب ({user} و {server})",
                       role="رول تلقائي اختياري")
async def welcome_cmd(interaction: discord.Interaction, action: app_commands.Choice[str],
                      channel: discord.TextChannel = None, text: str = None,
                      role: discord.Role = None):
    if action.value == "off":
        set_guild_setting(interaction.guild_id, "welcome", "false")
        msg = "وقفنا الترحيب 🤐"
    else:
        set_guild_setting(interaction.guild_id, "welcome", "true")
        if channel:
            set_guild_setting(interaction.guild_id, "welcome_channel", channel.id)
        if text:
            set_guild_setting(interaction.guild_id, "welcome_text", text)
        if role:
            set_guild_setting(interaction.guild_id, "welcome_role", role.id)
        msg = "تم إعداد الترحيب 👋" + (f" في {channel.mention}" if channel else "")
    await interaction.response.send_message(embed=bui.success_embed("الترحيب", msg), ephemeral=True)


@bot.tree.command(name="automod", description="فلتر روابط الدعوات/السبام/الكابس")
@app_commands.checks.has_permissions(manage_guild=True)
@app_commands.choices(action=[
    app_commands.Choice(name="تشغيل", value="on"),
    app_commands.Choice(name="إيقاف", value="off")])
async def automod_cmd(interaction: discord.Interaction, action: app_commands.Choice[str]):
    set_guild_setting(interaction.guild_id, "automod",
                      "true" if action.value == "on" else "false")
    await interaction.response.send_message(embed=bui.success_embed(
        "الأوتومود", "شغال 🛡️ (الأونر والإدارة مستثنون)" if action.value == "on" else "مطفي 🤐"),
        ephemeral=True)


@bot.tree.command(name="rank", description="مستواك وXP")
@app_commands.describe(member="عضو آخر (اختياري)")
async def rank_cmd(interaction: discord.Interaction, member: discord.Member = None):
    target = member or interaction.user
    data = store.get_xp(interaction.guild_id or 0, target.id)
    level, in_level, needed = feat.xp_progress(data["xp"])
    rank = store.rank_of(interaction.guild_id or 0, target.id)
    await interaction.response.send_message(embed=bui.rank_embed(
        target.display_name, level, data["xp"], in_level, needed,
        data.get("messages", 0), rank, target.display_avatar.url))


@bot.tree.command(name="leaderboard", description="لوحة صدارة XP")
async def leaderboard_cmd(interaction: discord.Interaction):
    rows = []
    for r in store.leaderboard(interaction.guild_id or 0, 10):
        member = interaction.guild.get_member(r["user_id"]) if interaction.guild else None
        rows.append((member.display_name if member else str(r["user_id"]),
                     r["level"], r["xp"]))
    await interaction.response.send_message(embed=bui.leaderboard_embed(rows))


@bot.tree.command(name="poll", description="تصويت بأزرار")
@app_commands.describe(question="السؤال", options="الخيارات مفصولة بـ | (2-5)")
async def poll_cmd(interaction: discord.Interaction, question: str, options: str):
    opts = [o.strip() for o in options.split("|") if o.strip()][:5]
    if len(opts) < 2:
        await interaction.response.send_message(
            embed=bui.error_embed("خيارين على الأقل", "مثال: `إي | لا | يمكن`"), ephemeral=True)
        return
    await interaction.response.send_message(
        embed=bui.poll_embed(question, opts, [0] * len(opts)), view=PollView(question, opts))


@bot.tree.command(name="coin", description="ارم عملة")
async def coin_cmd(interaction: discord.Interaction):
    await interaction.response.send_message(feat.fun_result("coin"))


@bot.tree.command(name="dice", description="ارم نرد")
async def dice_cmd(interaction: discord.Interaction):
    await interaction.response.send_message(feat.fun_result("dice"))


@bot.tree.command(name="eightball", description="كرة الحظ")
@app_commands.describe(question="سؤالك")
async def eightball_cmd(interaction: discord.Interaction, question: str):
    await interaction.response.send_message(f"🎱 {question}\n{feat.fun_result('8ball')}")


@bot.tree.command(name="giveaway", description="سحب بجائزة")
@app_commands.checks.has_permissions(manage_guild=True)
@app_commands.describe(duration="المدة مثال 10m أو ساعة", prize="الجائزة")
async def giveaway_cmd(interaction: discord.Interaction, duration: str, prize: str):
    secs = feat.parse_duration(duration)
    if not secs:
        await interaction.response.send_message(
            embed=bui.error_embed("ما فهمت المدة", "جرّب `10m` أو `ساعة`"), ephemeral=True)
        return
    ends = time.time() + secs
    gid = store.add_giveaway(interaction.guild_id, interaction.channel_id,
                             prize, ends, interaction.user.id)
    ends_txt = _dt.datetime.fromtimestamp(ends, feat.RIYADH).strftime("%H:%M")
    await interaction.response.send_message(
        embed=bui.giveaway_embed(prize, ends_txt, [], interaction.user.display_name),
        view=GiveawayView(gid))
    msg = await interaction.original_response()
    store.set_giveaway_message(gid, msg.id)


@bot.tree.command(name="summarize", description="لخّص آخر رسائل الروم")
@app_commands.describe(count="عدد الرسائل (10-100)")
async def summarize_cmd(interaction: discord.Interaction, count: int = 50):
    await interaction.response.defer(thinking=True)
    lines = []
    async for m in interaction.channel.history(limit=max(10, min(count, 100))):
        if m.content.strip():
            lines.append(f"{m.author.display_name}: {m.content[:300]}")
    lines.reverse()
    if not lines:
        await interaction.followup.send("ما فيه رسائل ألخصها 😅"); return
    answer = await brain.generate(
        message="لخّص المحادثة ذي بالعامية السعودية بنقاط قصيرة، أهم المواضيع والقرارات:\n\n"
                + "\n".join(lines)[-8000:],
        history=[], bot_name=Config.BOT_NAME)
    await interaction.followup.send(embed=bui.make_embed("📝 ملخص الروم", answer[:4000]))


@bot.tree.command(name="translate", description="ترجم نص")
@app_commands.describe(text="النص", to="اللغة الهدف مثال: English / عربي / Español")
async def translate_cmd(interaction: discord.Interaction, text: str, to: str = "English"):
    await interaction.response.defer(thinking=True)
    answer = await brain.generate(
        message=f"Translate the following to {to}. Output ONLY the translation, "
                f"in a natural casual register:\n\n{text[:2000]}",
        history=[], bot_name=Config.BOT_NAME)
    await interaction.followup.send(embed=bui.make_embed("🌍 الترجمة", answer[:4000]))


@bot.tree.command(name="quote", description="احفظ أو اعرض اقتباسات")
@app_commands.choices(action=[
    app_commands.Choice(name="حفظ آخر رسالة", value="save"),
    app_commands.Choice(name="عرض", value="list")])
async def quote_cmd(interaction: discord.Interaction, action: app_commands.Choice[str]):
    if action.value == "list":
        lines = [f"**{q['author']}**: {q['content']}"
                 for q in store.quotes(interaction.guild_id or 0, 50)]
        view = PagerView("💬 الاقتباسات", lines)
        await interaction.response.send_message(embed=view.embed(), view=view)
        return
    target = None
    async for m in interaction.channel.history(limit=10):
        if not m.author.bot and m.content.strip():
            target = m; break
    if target is None:
        await interaction.response.send_message("ما لقيت رسالة أحفظها 😅", ephemeral=True); return
    store.add_quote(interaction.guild_id or 0, target.author.display_name,
                    target.content, interaction.user.id)
    await interaction.response.send_message(embed=bui.success_embed(
        "انحفظ الاقتباس", f"**{target.author.display_name}**: {target.content[:500]}"))


@bot.tree.command(name="memory", description="وش أتذكره عنك")
@app_commands.choices(action=[
    app_commands.Choice(name="عرض", value="view"),
    app_commands.Choice(name="مسح", value="clear")])
async def memory_cmd(interaction: discord.Interaction, action: app_commands.Choice[str]):
    if action.value == "clear":
        store.clear_facts(interaction.guild_id or 0, interaction.user.id)
        await interaction.response.send_message(
            embed=bui.success_embed("انمسحت", "نسيت كل الحقائق عنك 🧠"), ephemeral=True)
        return
    facts = store.facts(interaction.guild_id or 0, interaction.user.id)
    await interaction.response.send_message(embed=bui.make_embed(
        "🧠 وش أتذكره عنك",
        "\n".join("- " + f for f in facts) or "لسى ما تعلمت عنك شي، قل لي «اسمي...» أو «احب...»"),
        ephemeral=True)


@bot.tree.command(name="permissions", description="فحص صلاحيات البوت ورابط أقصى صلاحية")
async def permissions_cmd(interaction: discord.Interaction):
    if not interaction.guild:
        await interaction.response.send_message("داخل سيرفر بس 🙏", ephemeral=True); return
    me = interaction.guild.me
    granted = [name for name, value in me.guild_permissions if value]
    audit = feat.permission_audit(granted)
    pos = me.top_role.position
    fields = [("Administrator", "✅ عندي أقصى صلاحية" if audit["administrator"] else "❌ لا", True),
              ("موضع أعلى رول لي", str(pos), True)]
    if audit["missing"]:
        fields.append(("ناقصني", ", ".join(audit["missing"]), False))
    fields.append(("رابط أقصى صلاحية (Administrator)",
                   feat.invite_url(bot.user.id, administrator=True), False))
    await interaction.response.send_message(embed=bui.make_embed(
        "🛡️ صلاحياتي",
        "Administrator هي أقصى صلاحية يدعمها ديسكورد. الرابط تحت يعيد دعوتي بها — "
        "قرار صاحب السيرفر، وانتبه: صلاحية كاملة تعني ثقة كاملة بالبوت.",
        fields=fields), ephemeral=True)


@bot.tree.command(name="nickname", description="غيّر نكنيمك أو نكنيم عضو (إدارة)")
@app_commands.describe(name="النكنيم الجديد", member="العضو (اختياري، للإدارة)")
async def nickname_cmd(interaction: discord.Interaction, name: str,
                       member: discord.Member = None):
    target = member or interaction.user
    if target.id != interaction.user.id and not _is_guild_admin(interaction.user):
        await interaction.response.send_message("تغيير نكنيم غيرك للإدارة بس 🙏", ephemeral=True)
        return
    try:
        await target.edit(nick=name[:32])
        await interaction.response.send_message(embed=bui.success_embed(
            "تم", f"نكنيم {target.mention} صار **{name[:32]}**"))
    except discord.HTTPException:
        await interaction.response.send_message(embed=bui.error_embed(
            "ما قدرت", "غالبًا رتبته أعلى من رتبتي، ارفع رول البوت فوقه."), ephemeral=True)


@bot.tree.command(name="botprofile", description="عدّل بروفايل البوت نفسه (اسم/حالة/نكنيم)")
@app_commands.checks.has_permissions(manage_guild=True)
@app_commands.describe(nickname="نكنيم البوت بالسيرفر", status="حالة البوت",
                       avatar_url="رابط صورة جديدة للبوت")
async def botprofile_cmd(interaction: discord.Interaction, nickname: str = None,
                         status: str = None, avatar_url: str = None):
    done = []
    try:
        if nickname and interaction.guild:
            await interaction.guild.me.edit(nick=nickname[:32]); done.append("النكنيم")
        if status:
            await bot.change_presence(activity=discord.Game(name=status[:128]))
            done.append("الحالة")
        if avatar_url:
            import httpx as _httpx
            async with _httpx.AsyncClient(timeout=20) as client:
                resp = await client.get(avatar_url)
                resp.raise_for_status()
            await bot.user.edit(avatar=resp.content)
            done.append("الصورة")
    except Exception as error:
        await interaction.response.send_message(embed=bui.error_embed(
            "ما اكتمل", f"{type(error).__name__}: تغيير اسم/صورة البوت له حد معدل من ديسكورد."),
            ephemeral=True); return
    await interaction.response.send_message(embed=bui.success_embed(
        "بروفايلي", ("عدّلت: " + "، ".join(done)) if done else
        "عطني شي أعدّله: نكنيم/حالة/رابط صورة. ملاحظة: ما أقدر أعدّل بروفايل حسابك أنت، ديسكورد يمنع ذا على كل البوتات."),
        ephemeral=True)


# ------------------------------------------------------------- 5.1 voice music

async def handle_voice_request(guild, member, text_channel, req):
    """Shared natural/slash voice handling. Returns (text, embed, view)."""
    if not Config.MUSIC_ENABLED:
        return "الموسيقى مطفية من إعداداتي الحين 🙏", None, None
    if guild is None:
        return "الفويس يحتاج سيرفر، ما يشتغل بالخاص 🙏", None, None
    ok, reasons = music_mod.voice_available(Config.FFMPEG_PATH)
    if not ok and req.action != "diag":
        return ("ما أقدر أشغّل موسيقى الحين عشان الاستضافة ناقصها: "
                + "، ".join(reasons) + " 🙏"), None, None
    player = music_manager.player(guild.id)
    player.text_channel = text_channel
    vc = guild.voice_client

    if req.action == "diag":
        d = music_manager.diagnostics(guild)
        lines = [
            f"متصل بالفويس: {'✅ ' + d['channel'] if d['connected'] else '❌ لا'}",
            f"يشغّل الحين: {'✅' if d['playing'] else '❌'}"
            + (f" — {d['current']} ({d['elapsed']}ث/{d['duration']}ث)"
               if d["current"] else ""),
            f"موقوف مؤقتًا: {'✅' if d['paused'] else '❌'} | "
            f"الصوت: {d['volume']}% | بالقائمة: {d['queue']}",
            f"ffmpeg: {'✅ ' + d['ffmpeg_version'][:60] if d['ffmpeg_found'] else '❌ مو موجود'}",
            f"yt-dlp: {'✅' if d['yt_dlp'] else '❌'} | "
            f"PyNaCl: {'✅' if d['pynacl'] else '❌'} | "
            f"davey: {'✅' if d['davey'] else '❌'} | "
            f"opus: {'✅' if d['opus'] else '❌'}",
        ]
        if d["last_error"]:
            lines.append(f"آخر خطأ صوت باللوق: `{d['last_error'][:200]}`")
        text = "🩺 تشخيص الصوت الحقيقي:\n" + "\n".join(lines)
        if d["connected"] and d["current"]:
            restarted = await music_manager.restart_current(guild)
            if restarted:
                text += ("\n🔄 أعدت تشغيل الأغنية الحالية من مصدر "
                         "جديد بصيغة ثانية — اسمع الحين وقول لي.")
        elif not d["connected"]:
            text += "\nقول «ادخل الفويس وشغل اغنية عشوائية» وأبدأ."
        return text, None, None

    if req.action in ("skip", "stop", "pause", "resume", "leave",
                      "queue", "nowplaying", "volume"):
        if req.action == "queue":
            return None, music_mod.queue_embed(player), None
        if req.action == "nowplaying":
            if player.current:
                return None, music_mod.now_playing_embed(player.current, player), \
                    music_mod.MusicControls(music_manager, guild.id)
            return "ما فيه شي يشتغل الحين 🎧 قول «شغل اغنية عشوائية».", None, None
        if req.action == "volume":
            level = music_manager.set_volume(guild, req.volume)
            return f"🔊 الصوت صار {level}%", None, None
        if not vc or not vc.is_connected():
            return "أنا مو بالفويس أصلًا 😄 قول «ادخل الفويس».", None, None
        if req.action == "skip":
            return ("⏭️ تخطيتها، اللي بعدها جاية" if music_manager.skip(guild)
                    else "ما فيه شي يشتغل الحين"), None, None
        if req.action == "stop":
            await music_manager.stop(guild)
            return "⏹️ وقفت الموسيقى وفضّيت القائمة", None, None
        if req.action == "pause":
            return ("⏸️ وقفتها مؤقتًا" if music_manager.pause(guild)
                    else "ما فيه شي شغال أوقفه"), None, None
        if req.action == "resume":
            return ("▶️ كمّلنا" if music_manager.resume(guild)
                    else "ما فيه شي موقوف أكمّله"), None, None
        if req.action == "leave":
            await music_manager.leave(guild)
            return "طلعت من الفويس 👋 نادني إذا بغيتني أرجع.", None, None

    # join / play family: pick the voice channel.
    member_channel = member.voice.channel if getattr(member, "voice", None) else None
    if vc and vc.is_connected() and not req.alone:
        channel = vc.channel
    elif member_channel is not None and not req.alone:
        channel = member_channel
    else:
        channel = music_manager.pick_alone_channel(guild)
    if channel is None:
        return "ما لقيت روم فويس أقدر أدخله 🙏 سوّ روم صوتي أول.", None, None
    if member_channel is None and not req.alone and req.action != "join" \
            and not (vc and vc.is_connected()):
        return ("ادخل روم فويس أول وأنا أجيك 🎧 أو قول "
                "«ادخل فويس لحالك وشغل اغنية عشوائية»."), None, None
    perms = channel.permissions_for(guild.me) if guild.me else None
    if perms and not (perms.connect and perms.speak):
        return f"ما عندي صلاحية أدخل/أتكلم في **{channel.name}** 🙏", None, None

    try:
        if req.action == "join":
            await music_manager.join(guild, channel)
            music_manager._schedule_idle(guild)
            return f"دخلت **{channel.name}** 🎧 قول «شغل اغنية عشوائية» أو اطلب أغنية.", None, None
        if req.action in ("join_random", "play_random") or not req.query:
            status, track = await music_manager.play_random(
                guild, channel, text_channel,
                requester=member.display_name)
        else:
            status, track = await music_manager.play_query(
                guild, channel, text_channel, req.query,
                requester=member.display_name)
    except Exception as error:
        logger.warning("Voice playback failed: %s", error)
        return "صار خطأ وأنا أحاول أشغّلها 🙏 جرّب ثاني أو أغنية ثانية.", None, None
    if status == "not_found" or track is None:
        return "ما لقيت الأغنية ذي 🙏 جرّب اسم ثاني أو رابط مباشر.", None, None
    if status == "queue_full":
        return "القائمة مليانة خلاص 😅 خلّص اللي فيها أول.", None, None
    if status == "queued":
        return (f"🎵 أضفتها للقائمة ({len(player.queue)}): **{track.title}**",
                None, None)
    return None, music_mod.now_playing_embed(track, player), \
        music_mod.MusicControls(music_manager, guild.id)


async def natural_voice_request(message, user_message):
    req = music_mod.detect_voice_request(user_message)
    if req is None:
        return False
    guild_id = message.guild.id if message.guild else 0
    async with message.channel.typing():
        text, embed, view = await handle_voice_request(
            message.guild, message.author, message.channel, req)
    if embed is not None:
        await message.reply(embed=embed, view=view, mention_author=False)
        save_exchange(guild_id, message.author.id, user_message,
                      "[موسيقى بالفويس]")
    else:
        await message.reply(text, mention_author=False)
        save_exchange(guild_id, message.author.id, user_message, text)
    await maybe_react(message, user_message, forced_emoji="🎧")
    return True


async def _voice_slash(interaction, req):
    await interaction.response.defer()
    text, embed, view = await handle_voice_request(
        interaction.guild, interaction.user, interaction.channel, req)
    if embed is not None:
        await interaction.followup.send(embed=embed, view=view)
    else:
        await interaction.followup.send(text)


@bot.tree.command(name="join", description="يدخل روم الفويس حقك")
async def join_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("join"))


@bot.tree.command(name="leave", description="يطلع من الفويس")
async def leave_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("leave"))


@bot.tree.command(name="play", description="يشغل أغنية بالاسم أو الرابط")
@app_commands.describe(query="اسم الأغنية أو رابطها")
async def play_cmd(interaction: discord.Interaction, query: str):
    await _voice_slash(interaction,
                       music_mod.VoiceRequest("play", query=query))


@bot.tree.command(name="random", description="يشغل أغنية عشوائية")
async def random_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("play_random"))


@bot.tree.command(name="skip", description="يتخطى الأغنية الحالية")
async def skip_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("skip"))


@bot.tree.command(name="stop", description="يوقف الموسيقى ويفضي القائمة")
async def stop_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("stop"))


@bot.tree.command(name="pause", description="إيقاف مؤقت")
async def pause_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("pause"))


@bot.tree.command(name="resume", description="يكمل التشغيل")
async def resume_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("resume"))


@bot.tree.command(name="queue", description="يعرض قائمة التشغيل")
async def queue_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("queue"))


@bot.tree.command(name="nowplaying", description="وش يشتغل الحين؟")
async def nowplaying_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("nowplaying"))


@bot.tree.command(name="volume", description="يضبط مستوى الصوت 0-100")
@app_commands.describe(level="مستوى الصوت من 0 الى 100")
async def volume_cmd(interaction: discord.Interaction,
                     level: app_commands.Range[int, 0, 100]):
    await _voice_slash(interaction,
                       music_mod.VoiceRequest("volume", volume=level))


@bot.tree.command(name="voicediag", description="تشخيص حالة الصوت والفويس الحقيقية")
async def voicediag_cmd(interaction: discord.Interaction):
    await _voice_slash(interaction, music_mod.VoiceRequest("diag"))


@bot.tree.command(name="help", description="عرض أوامر Bloomy")
async def help_command(interaction: discord.Interaction):
    await interaction.response.send_message(
        embed=bui.help_embed("chat"), view=HelpView(), ephemeral=True)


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
