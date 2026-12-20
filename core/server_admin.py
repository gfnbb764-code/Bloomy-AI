"""Natural-language Discord server management for BloomyAI.

Safety model:
- Only the guild owner or a member with Administrator may request actions.
- The bot's own permissions and role hierarchy are checked before acting.
- Created roles get NO permissions; dangerous permissions are never granted.
- Role assignment/removal/rename/delete only for roles below both the
  bot's top role and (unless requester is owner) the requester's top role.
- The guild owner can never be modified.
- Destructive actions (delete channel/category/role, rename server)
  require explicit confirmation (handled by the caller with buttons).
- Ambiguous targets ask for clarification; never guess-delete.
Kick/ban/timeout are intentionally not implemented.
"""
import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger("BloomyAI")

DESTRUCTIVE = {"delete_channel", "delete_category", "delete_role", "rename_server"}

COLORS = {
    "احمر": 0xE74C3C, "أحمر": 0xE74C3C, "red": 0xE74C3C,
    "ازرق": 0x3498DB, "أزرق": 0x3498DB, "blue": 0x3498DB,
    "اخضر": 0x2ECC71, "أخضر": 0x2ECC71, "green": 0x2ECC71,
    "ذهبي": 0xF1C40F, "gold": 0xF1C40F, "golden": 0xF1C40F,
    "اصفر": 0xF1C40F, "أصفر": 0xF1C40F, "yellow": 0xF1C40F,
    "بنفسجي": 0x9B59B6, "purple": 0x9B59B6,
    "وردي": 0xE91E63, "pink": 0xE91E63,
    "برتقالي": 0xE67E22, "orange": 0xE67E22,
    "اسود": 0x2C2F33, "أسود": 0x2C2F33, "black": 0x2C2F33,
    "ابيض": 0xFFFFFF, "أبيض": 0xFFFFFF, "white": 0xFFFFFF,
    "سماوي": 0x00BCD4, "cyan": 0x00BCD4,
    "رمادي": 0x95A5A6, "gray": 0x95A5A6, "grey": 0x95A5A6,
}


@dataclass
class ServerAction:
    kind: str
    name: str = ""            # target/new name as written by the user
    new_name: str = ""        # rename destination / topic / nickname
    color: int = None
    seconds: int = None
    channel_id: int = None    # from <#id> mention
    role_id: int = None       # from <@&id> mention
    member_id: int = None     # from <@id> mention
    category_name: str = ""   # optional parent category for new channels
    raw: str = ""

    @property
    def destructive(self):
        return self.kind in DESTRUCTIVE


@dataclass
class ServerResult:
    # ok | refused | clarify | confirm_needed | error
    status: str
    message: str
    action: ServerAction = None
    description: str = ""     # human description for confirmation prompt


# ------------------------------------------------------------------ parsing
_NEGATIVE = re.compile(
    r"كيف\s+(اسوي|انشي|احذف|اغير|اعمل)|وش\s+معنى|"
    r"لا\s+(تسوي|تحذف|تغير|تعمل|تنشي)|"
    r"\bhow (do|to)\b|don'?t\s+(create|delete|rename|make)",
    re.I,
)
# Polite/capability prefix: «تقدر تصنع لي رومات؟» is a real request to
# route to server management (clarify names), not a meta question.
_POLITE_PREFIX = re.compile(
    r"^(?:هل\s+)?(?:تقدر|تقدرين|ممكن|لو\s+سمحت|تكفى|ابغاك|ابيك|"
    r"can\s+you|could\s+you|please)\s+",
    re.I,
)
_CREATE = (r"(?:سو|سوي|تسوي|انشئ|أنشئ|انشي|تنشئ|تنشي|اصنع|تصنع|"
           r"اعمل|تعمل|اضف|أضف|تضيف|create|make|add)")
_DELETE = r"(?:احذف|تحذف|امسح|تمسح|شيل|delete|remove)"
_RENAME = r"(?:غير|غيّر|تغير|بدل|بدّل|تبدل|rename|change)"
_CHANNEL_WORD = r"(?:روم|رومات|قناة|قناه|قنوات|channels?|rooms?)"
_CATEGORY_WORD = r"(?:كاتقوري|كاتقوريات|كاتيجوري|كاتغوري|قسم|أقسام|اقسام|تصنيف|categor(?:y|ies))"
_ROLE_WORD = r"(?:رول|رولات|رتبة|رتبه|رتب|دور|roles?)"
_NAME_MARKER = r"(?:اسمه|اسمها|باسم|named|called|name is|:)?"


def _clean_name(raw):
    name = str(raw or "").strip()
    name = re.sub(r"<[#@][!&]?\d+>", "", name).strip()
    name = name.strip(" .،,!؟?:;-–—\"'«»()[]")
    name = re.sub(r"^(ال|the)\s+", "", name, flags=re.I)
    # Drop trailing color / category clauses accidentally captured.
    name = re.split(r"\s+(?:لونه|لونها|لون|color|في\s+(?:كاتقوري|كاتيجوري|قسم)|"
                    r"in\s+(?:category|the category))\b", name, flags=re.I)[0]
    # Trailing vocative («... يا كلب؟») is addressing the bot, not a name.
    name = re.sub(r"\s+يا\s+(?:كلب|وحش|بطل|ذيب|حمود|بلومي|bloomy)\s*$",
                  "", name, flags=re.I)
    return name.strip(" .،,!؟?:;-–—\"'«»()[]")[:100]


def _extract_color(text):
    match = re.search(r"#([0-9a-fA-F]{6})\b", text)
    if match:
        return int(match.group(1), 16)
    match = re.search(r"(?:لونه|لونها|لون|color(?:ed)?)\s+(\S+)", text, re.I)
    if match:
        return COLORS.get(match.group(1).strip(" .،,").lower())
    return None


def _mentions(text):
    channel = re.search(r"<#(\d+)>", text)
    role = re.search(r"<@&(\d+)>", text)
    member = re.search(r"<@!?(\d+)>", text)
    return (
        int(channel.group(1)) if channel else None,
        int(role.group(1)) if role else None,
        int(member.group(1)) if member else None,
    )


def parse_server_action(text):
    """Parse a natural server-management request, or return None."""
    raw = str(text or "").strip()
    if not raw or _NEGATIVE.search(raw):
        return None
    raw = _POLITE_PREFIX.sub("", raw, count=1).strip()
    channel_id, role_id, member_id = _mentions(raw)
    low = raw.lower()

    def action(kind, **kw):
        return ServerAction(kind, channel_id=channel_id, role_id=role_id,
                            member_id=member_id, raw=raw, **kw)

    # Slowmode (before generic channel edits).
    if re.search(r"سلو\s*مود|slow\s*mode|slowmode", low):
        if re.search(r"(الغي|إلغي|الغاء|طفي|وقف|off|disable|remove)", low):
            return action("slowmode", seconds=0)
        match = re.search(r"(\d+)\s*(ثانيه|ثانية|ثواني|seconds?|secs?|s\b|دقيقه|دقيقة|minutes?|mins?)", low)
        if match:
            value = int(match.group(1))
            if match.group(2).startswith(("دقي", "min")):
                value *= 60
            return action("slowmode", seconds=max(0, min(value, 21600)))
        match = re.search(r"(?:سلو\s*مود|slow\s*mode|slowmode)\s*(?:الى|إلى|to)?\s*(\d+)", low)
        if match:
            return action("slowmode", seconds=max(0, min(int(match.group(1)), 21600)))
        return None

    # Channel topic.
    match = re.search(
        rf"(?:حط|غير|غيّر|بدل|set|change)\s+(?:موضوع|وصف|topic)\s+"
        rf"(?:ال{_CHANNEL_WORD}|{_CHANNEL_WORD}\s+(\S+)|the channel)?\s*"
        rf"(?:الى|إلى|to|:)?\s*(.+)", raw, re.I)
    if match and re.search(r"موضوع|topic", low):
        return action("set_topic", name=_clean_name(match.group(1) or ""),
                      new_name=_clean_name(match.group(2)))

    # Rename server.
    match = re.search(
        rf"{_RENAME}\s+(?:اسم\s+)?(?:السيرفر|سيرفر|server(?:\s+name)?)\s*"
        rf"(?:الى|إلى|to|:)\s*(.+)", raw, re.I)
    if match:
        return action("rename_server", new_name=_clean_name(match.group(1)))

    # Nickname of mentioned member.
    match = re.search(
        rf"(?:{_RENAME}|حط|set)\s+(?:لقب|نيك\s*نيم|nickname|nick)\s*"
        rf"(?:<@!?\d+>)?\s*(?:الى|إلى|to|:)?\s*(.+)", raw, re.I)
    if match and member_id:
        return action("set_nickname", new_name=_clean_name(match.group(1)))

    # Assign / remove role (member mention required to know who).
    match = re.search(
        rf"(?:عط|اعطي|أعطي|اعط|give)\s+(?:<@!?\d+>\s*)?{_ROLE_WORD}\s+(.+)", raw, re.I)
    if match:
        return action("assign_role", name=_clean_name(match.group(1)))
    # «عط فلان رول VIP» without a mention: parse it so execution can ask
    # for a mention instead of silently chatting.
    match = re.search(
        rf"(?:عط|اعطي|أعطي|اعط|give)\s+.+?\s+{_ROLE_WORD}\s+(.+)", raw, re.I)
    if match:
        return action("assign_role", name=_clean_name(match.group(1)))
    match = re.search(
        rf"(?:شيل|اسحب|remove)\s+{_ROLE_WORD}\s+(.+?)\s+(?:من|from)\s+<@!?\d+>",
        raw, re.I)
    if match:
        return action("remove_role", name=_clean_name(match.group(1)))
    match = re.search(
        rf"(?:remove)\s+(?:the\s+)?{_ROLE_WORD}\s+(.+?)\s+from\s+<@!?\d+>",
        raw, re.I)
    if match:
        return action("remove_role", name=_clean_name(match.group(1)))

    # Plural creation without a concrete list («تقدر تصنع لي رومات؟»):
    # route to server management and ask how many / which names. Never
    # fall through to image generation or invent channel names.
    match = re.search(
        rf"{_CREATE}\s+(?:لي\s+)?"
        r"(رومات|قنوات|رولات|كاتقوريات|channels|rooms|roles|categories)\b",
        raw, re.I)
    if match:
        labels = {"رومات": "رومات", "قنوات": "رومات", "channels": "رومات",
                  "rooms": "رومات", "رولات": "رولات", "roles": "رولات",
                  "كاتقوريات": "كاتقوريات", "categories": "كاتقوريات"}
        return action("server_clarify",
                      name=labels[match.group(1).lower()])

    # Roles: create / delete / rename.
    match = re.search(
        rf"{_CREATE}\s+(?:لي\s+)?{_ROLE_WORD}\s*{_NAME_MARKER}\s*(.*)", raw, re.I)
    if match:
        return action("create_role", name=_clean_name(match.group(1)),
                      color=_extract_color(raw))
    match = re.search(
        rf"{_DELETE}\s+(?:ال)?{_ROLE_WORD}\s*(?:<@&\d+>)?\s*(.*)", raw, re.I)
    if match and (role_id or _clean_name(match.group(1))):
        return action("delete_role", name=_clean_name(match.group(1)))
    match = re.search(
        rf"{_RENAME}\s+(?:اسم\s+)?(?:ال)?{_ROLE_WORD}\s+(.+?)\s+(?:الى|إلى|to)\s+(.+)",
        raw, re.I)
    if match:
        return action("rename_role", name=_clean_name(match.group(1)),
                      new_name=_clean_name(match.group(2)))

    # Categories: create / delete / rename.
    match = re.search(
        rf"{_CREATE}\s+(?:لي\s+)?{_CATEGORY_WORD}\s*{_NAME_MARKER}\s*(.*)", raw, re.I)
    if match:
        return action("create_category", name=_clean_name(match.group(1)))
    match = re.search(
        rf"{_DELETE}\s+(?:ال)?{_CATEGORY_WORD}\s*(.+)", raw, re.I)
    if match:
        return action("delete_category", name=_clean_name(match.group(1)))
    match = re.search(
        rf"{_RENAME}\s+(?:اسم\s+)?(?:ال)?{_CATEGORY_WORD}\s+(.+?)\s+(?:الى|إلى|to)\s+(.+)",
        raw, re.I)
    if match:
        return action("rename_category", name=_clean_name(match.group(1)),
                      new_name=_clean_name(match.group(2)))

    # Channels: rename (named or current), delete, create text/voice.
    match = re.search(
        rf"{_RENAME}\s+(?:اسم\s+)?(?:ال)?{_CHANNEL_WORD}\s+(.+?)\s+(?:الى|إلى|to)\s+(.+)",
        raw, re.I)
    if match:
        return action("rename_channel", name=_clean_name(match.group(1)),
                      new_name=_clean_name(match.group(2)))
    match = re.search(
        rf"{_RENAME}\s+(?:اسم\s+)?(?:ال{_CHANNEL_WORD}|the channel|this channel)\s*"
        rf"(?:الى|إلى|to)\s+(.+)", raw, re.I)
    if match:
        return action("rename_channel", name="",
                      new_name=_clean_name(match.group(1)))
    match = re.search(
        rf"{_DELETE}\s+(?:ال)?{_CHANNEL_WORD}\s*(?:<#\d+>)?\s*(.*)", raw, re.I)
    if match and (channel_id or _clean_name(match.group(1))):
        return action("delete_channel", name=_clean_name(match.group(1)))
    match = re.search(
        rf"{_CREATE}\s+(?:لي\s+)?{_CHANNEL_WORD}\s*(صوتي|صوتيه|كتابي|نصي|voice|text)?\s*"
        rf"{_NAME_MARKER}\s*(.*)", raw, re.I)
    if match:
        voice = (match.group(1) or "").lower() in ("صوتي", "صوتيه", "voice")
        category = ""
        cat_match = re.search(
            rf"(?:في|داخل|in)\s+(?:ال)?{_CATEGORY_WORD}\s+(.+)$", raw, re.I)
        if cat_match:
            category = _clean_name(cat_match.group(1))
        return action("create_voice_channel" if voice else "create_text_channel",
                      name=_clean_name(match.group(2)), category_name=category)
    # «سو روم صوتي اسمه X» word order variant.
    match = re.search(
        rf"{_CREATE}\s+(?:لي\s+)?(صوتي|voice)\s+{_CHANNEL_WORD}\s*{_NAME_MARKER}\s*(.*)",
        raw, re.I)
    if match:
        return action("create_voice_channel", name=_clean_name(match.group(2)))
    return None


# -------------------------------------------------------------- permissions
def is_owner(member, guild):
    return bool(member and guild and member.id == guild.owner_id)


def can_manage_server(member, guild):
    """Only guild owner or Administrator permission."""
    if not member or not guild:
        return False
    if is_owner(member, guild):
        return True
    perms = getattr(member, "guild_permissions", None)
    return bool(perms and getattr(perms, "administrator", False))


_BOT_PERMISSION = {
    "create_text_channel": "manage_channels",
    "create_voice_channel": "manage_channels",
    "delete_channel": "manage_channels",
    "rename_channel": "manage_channels",
    "create_category": "manage_channels",
    "delete_category": "manage_channels",
    "rename_category": "manage_channels",
    "set_topic": "manage_channels",
    "slowmode": "manage_channels",
    "create_role": "manage_roles",
    "delete_role": "manage_roles",
    "rename_role": "manage_roles",
    "assign_role": "manage_roles",
    "remove_role": "manage_roles",
    "rename_server": "manage_guild",
    "set_nickname": "manage_nicknames",
}
_PERMISSION_AR = {
    "manage_channels": "إدارة القنوات (Manage Channels)",
    "manage_roles": "إدارة الرولات (Manage Roles)",
    "manage_guild": "إدارة السيرفر (Manage Server)",
    "manage_nicknames": "إدارة الألقاب (Manage Nicknames)",
}


def _top_position(member):
    top = getattr(member, "top_role", None)
    return getattr(top, "position", 0) if top else 0


def _normalize_name(name):
    name = str(name or "").lower().replace("-", " ").replace("_", " ")
    for src, dst in (("إ", "ا"), ("أ", "ا"), ("آ", "ا"), ("ة", "ه"), ("ى", "ي")):
        name = name.replace(src, dst)
    return re.sub(r"\s+", " ", name).strip()


def resolve_by_name(items, name):
    """Return (match, candidates). Exact > prefix > contains; ambiguous
    returns (None, candidates) so the caller asks instead of guessing."""
    wanted = _normalize_name(name)
    if not wanted:
        return None, []
    exact = [i for i in items if _normalize_name(i.name) == wanted]
    if len(exact) == 1:
        return exact[0], exact
    if len(exact) > 1:
        return None, exact
    prefix = [i for i in items if _normalize_name(i.name).startswith(wanted)]
    if len(prefix) == 1:
        return prefix[0], prefix
    if len(prefix) > 1:
        return None, prefix
    contains = [i for i in items if wanted in _normalize_name(i.name)]
    if len(contains) == 1:
        return contains[0], contains
    return None, contains


def _clarify(kind_ar, candidates):
    names = "، ".join(f"«{c.name}»" for c in candidates[:8])
    return ServerResult(
        "clarify",
        f"لقيت أكثر من {kind_ar} يطابق الاسم: {names}. "
        "حدّد لي أي واحد بالضبط (اكتب الاسم كامل أو منشنه) وما نفّذت شي.",
    )


def _not_found(kind_ar, name):
    return ServerResult(
        "clarify",
        f"ما لقيت {kind_ar} باسم «{name}». تأكد من الاسم أو منشنه، وما نفّذت شي.",
    )


def _role_hierarchy_block(role, guild, requester, bot_member):
    if getattr(role, "managed", False):
        return "هذا الرول تديره خدمة/بوت ثاني، ما أقدر أعدّله."
    is_default = getattr(role, "is_default", None)
    if callable(is_default) and is_default():
        return "رول @everyone ما يتعدّل ولا يتحذف."
    if role.position >= _top_position(bot_member):
        return ("هذا الرول أعلى من رول البوت أو مساوي له. "
                "ارفع رول Bloomy فوقه في إعدادات السيرفر أولاً.")
    if not is_owner(requester, guild) and role.position >= _top_position(requester):
        return "هذا الرول أعلى من رولك أو مساوي له، ما تقدر تعدّله عن طريقي."
    return None


async def execute_server_action(action, guild, requester, bot_member,
                                current_channel=None, confirmed=False):
    """Validate + execute one parsed action. Duck-typed for tests."""
    if guild is None:
        return ServerResult("refused", "إدارة السيرفر تشتغل داخل سيرفر فقط، مو في الخاص.", action)
    if not can_manage_server(requester, guild):
        return ServerResult(
            "refused",
            "⛔ إدارة السيرفر عن طريقي للأونر أو اللي عنده صلاحية "
            "Administrator فقط. ما نفّذت شي.",
            action,
        )
    needed = _BOT_PERMISSION.get(action.kind)
    bot_perms = getattr(bot_member, "guild_permissions", None)
    if needed and not (bot_perms and (
            getattr(bot_perms, "administrator", False)
            or getattr(bot_perms, needed, False))):
        return ServerResult(
            "refused",
            f"⛔ البوت نفسه ما عنده صلاحية {_PERMISSION_AR[needed]}. "
            "فعّلها لرول Bloomy من إعدادات السيرفر وجرّب ثاني.",
            action,
        )

    reason = f"BloomyAI: requested by {getattr(requester, 'id', '?')}"
    kind = action.kind

    # --- resolve targets first (clarify before any confirmation) ---
    channel = category = role = member = None
    if kind in ("delete_channel", "rename_channel", "set_topic", "slowmode"):
        if action.channel_id:
            channel = next((c for c in guild.channels if c.id == action.channel_id), None)
        elif action.name:
            channel, candidates = resolve_by_name(guild.channels, action.name)
            if channel is None:
                return _clarify("روم", candidates) if candidates else \
                    _not_found("روم", action.name)
        else:
            channel = current_channel
        if channel is None:
            return _not_found("روم", action.name or "الحالي")
    if kind in ("delete_category", "rename_category"):
        category, candidates = resolve_by_name(guild.categories, action.name)
        if category is None:
            return _clarify("كاتقوري", candidates) if candidates else \
                _not_found("كاتقوري", action.name)
    if kind in ("delete_role", "rename_role", "assign_role", "remove_role"):
        if action.role_id:
            role = next((r for r in guild.roles if r.id == action.role_id), None)
        else:
            role, candidates = resolve_by_name(guild.roles, action.name)
            if role is None:
                return _clarify("رول", candidates) if candidates else \
                    _not_found("رول", action.name)
        if role is None:
            return _not_found("رول", action.name)
        block = _role_hierarchy_block(role, guild, requester, bot_member)
        if block:
            return ServerResult("refused", f"⛔ {block} ما نفّذت شي.", action)
    if kind in ("assign_role", "remove_role", "set_nickname"):
        if not action.member_id:
            return ServerResult(
                "clarify",
                "منشن العضو المقصود (@العضو) عشان أعرف مين، وما نفّذت شي.",
                action,
            )
        member = next((m for m in guild.members if m.id == action.member_id), None)
        if member is None:
            return ServerResult("clarify", "ما لقيت العضو المنشن في السيرفر.", action)
        if is_owner(member, guild):
            return ServerResult(
                "refused", "⛔ أونر السيرفر ما يتعدّل. ما نفّذت شي.", action)
        if kind == "set_nickname":
            if _top_position(member) >= _top_position(bot_member):
                return ServerResult(
                    "refused",
                    "⛔ رول العضو أعلى من رول البوت أو مساوي له. ما نفّذت شي.",
                    action)
            if (not is_owner(requester, guild)
                    and _top_position(member) >= _top_position(requester)
                    and member.id != requester.id):
                return ServerResult(
                    "refused",
                    "⛔ رول العضو أعلى من رولك أو مساوي له. ما نفّذت شي.",
                    action)

    # --- confirmation gate for destructive actions ---
    if action.destructive and not confirmed:
        if kind == "delete_channel":
            target = f"حذف الروم «{channel.name}» نهائياً بكل رسائله"
        elif kind == "delete_category":
            target = (f"حذف الكاتقوري «{category.name}» "
                      "(الرومات اللي فيه تبقى بدون كاتقوري)")
        elif kind == "delete_role":
            target = f"حذف الرول «{role.name}» من كل الأعضاء"
        else:  # rename_server
            target = f"تغيير اسم السيرفر إلى «{action.new_name}»"
        return ServerResult(
            "confirm_needed",
            f"⚠️ تأكيد: تبغى {target}؟",
            action, description=target,
        )

    # --- execute ---
    try:
        if kind == "server_clarify":
            return ServerResult(
                "clarify",
                f"إي أقدر أسوي {action.name} 😄 كم واحد تبغى ووش أسمائهم؟ "
                "اكتبهم لي واحد واحد، مثلاً: «سو روم اسمه ألعاب» "
                "و«سو روم صوتي اسمه عام».",
                action,
            )
        if kind == "create_text_channel" or kind == "create_voice_channel":
            if not action.name:
                return ServerResult(
                    "clarify",
                    "إي أقدر 😄 وش اسم الروم الجديد؟ مثال: "
                    "«سو روم اسمه ألعاب» أو «سو روم صوتي اسمه عام».",
                    action)
            parent = None
            if action.category_name:
                parent, candidates = resolve_by_name(
                    guild.categories, action.category_name)
                if parent is None:
                    return _clarify("كاتقوري", candidates) if candidates else \
                        _not_found("كاتقوري", action.category_name)
            creator = (guild.create_voice_channel if kind == "create_voice_channel"
                       else guild.create_text_channel)
            created = await creator(action.name, category=parent, reason=reason)
            label = "الصوتي" if kind == "create_voice_channel" else "الكتابي"
            message = f"✅ سوّيت الروم {label} «{created.name}»."
        elif kind == "delete_channel":
            name = channel.name
            await channel.delete(reason=reason)
            message = f"✅ حذفت الروم «{name}»."
        elif kind == "rename_channel":
            old = channel.name
            await channel.edit(name=action.new_name, reason=reason)
            message = f"✅ غيّرت اسم الروم من «{old}» إلى «{action.new_name}»."
        elif kind == "set_topic":
            await channel.edit(topic=action.new_name, reason=reason)
            message = f"✅ حطّيت موضوع الروم «{channel.name}»: {action.new_name}"
        elif kind == "slowmode":
            await channel.edit(slowmode_delay=action.seconds, reason=reason)
            message = (f"✅ ألغيت السلو مود في «{channel.name}»."
                       if action.seconds == 0 else
                       f"✅ حطّيت سلو مود {action.seconds} ثانية في «{channel.name}».")
        elif kind == "create_category":
            if not action.name:
                return ServerResult("clarify", "وش اسم الكاتقوري الجديد؟", action)
            created = await guild.create_category(action.name, reason=reason)
            message = f"✅ سوّيت الكاتقوري «{created.name}»."
        elif kind == "delete_category":
            name = category.name
            await category.delete(reason=reason)
            message = f"✅ حذفت الكاتقوري «{name}» (روماته باقية بدون كاتقوري)."
        elif kind == "rename_category":
            old = category.name
            await category.edit(name=action.new_name, reason=reason)
            message = f"✅ غيّرت اسم الكاتقوري من «{old}» إلى «{action.new_name}»."
        elif kind == "create_role":
            if not action.name:
                return ServerResult("clarify", "وش اسم الرول الجديد؟", action)
            kwargs = {"name": action.name, "reason": reason}
            if action.color is not None:
                kwargs["color"] = action.color
            # No permissions argument: created roles start with none.
            created = await guild.create_role(**kwargs)
            message = (f"✅ سوّيت الرول «{created.name}» بدون أي صلاحيات. "
                       "عدّل صلاحياته يدوياً من إعدادات السيرفر إذا احتجت.")
        elif kind == "delete_role":
            name = role.name
            await role.delete(reason=reason)
            message = f"✅ حذفت الرول «{name}»."
        elif kind == "rename_role":
            old = role.name
            await role.edit(name=action.new_name, reason=reason)
            message = f"✅ غيّرت اسم الرول من «{old}» إلى «{action.new_name}»."
        elif kind == "assign_role":
            await member.add_roles(role, reason=reason)
            message = f"✅ عطيت {member.display_name} رول «{role.name}»."
        elif kind == "remove_role":
            await member.remove_roles(role, reason=reason)
            message = f"✅ شلت رول «{role.name}» من {member.display_name}."
        elif kind == "rename_server":
            old = guild.name
            await guild.edit(name=action.new_name, reason=reason)
            message = f"✅ غيّرت اسم السيرفر من «{old}» إلى «{action.new_name}»."
        elif kind == "set_nickname":
            await member.edit(nick=action.new_name or None, reason=reason)
            message = f"✅ صار لقب {member.display_name} «{action.new_name}»."
        else:
            return ServerResult("error", "إجراء غير معروف.", action)
    except Exception as exc:
        logger.warning("Server action %s failed (%s)", kind, type(exc).__name__)
        return ServerResult(
            "error",
            "تعذّر تنفيذ الإجراء في Discord. تأكد من صلاحيات البوت "
            "وترتيب روله، وجرّب ثاني.",
            action,
        )
    logger.info(
        "Server action executed | kind=%s guild=%s requester=%s",
        kind, getattr(guild, "id", "?"), getattr(requester, "id", "?"),
    )
    return ServerResult("ok", message, action)
