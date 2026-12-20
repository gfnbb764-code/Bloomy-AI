"""Tasteful auto-reactions for BloomyAI (Arabic + English).

The bot reacts to messages it engages with when the content clearly
matches a sentiment/topic, with a chance roll + per-user cooldown so it
never spams. Image/search/server actions always react (handled by the
caller with fixed emojis). Pure/offline so it is unit-testable.
"""
import random
import re
import time

from core.intent import normalize

# (emoji, pattern) — first match wins, ordered most specific first.
_RULES = [
    ("🎨", re.compile(
        r"(سو|سوي|اصنع|ارسم|ولد|صمم|عطيني|عطني|ابي|ابغى|وريني)\b[^.!؟?]{0,20}"
        r"\b(صوره|رسمه|لوحه|شعار|خلفيه)\b|"
        r"\b(draw|generate|create|make|send|give|show)\b[^.!؟?]{0,20}"
        r"\b(image|picture|photo|drawing|logo)\b|"
        r"\b(draw|paint|design|render)\s+(me\s+)?\w+")),
    ("🔎", re.compile(
        r"\b(ابحث|دور|فتش|search|google|look up)\b|"
        r"(اخر|احدث)\s+اخبار|\b(latest|breaking)\s+news\b")),
    ("🛡️", re.compile(
        r"\b(سو|سوي|احذف|غير|انشئ|اصنع)\b[^.!؟?]{0,20}"
        r"\b(روم|كاتقوري|رول|سيرفر|channel|category|role|server)\b")),
    ("😂", re.compile(
        r"ه{3,}|خ{3,}|😂|🤣|💀|ضحك|يموت ضحك|نكت|"
        r"\b(lol|lmao|haha+|funny|joke)\b")),
    ("😢", re.compile(
        r"حزين|زعلان|تعبان|مريض|بكيت|ابكي|ضايق|مكتئب|وحيد|خسرت|مات|"
        r"😢|😭|💔|\b(sad|tired|sick|crying|depressed|lonely)\b")),
    ("🎉", re.compile(
        r"مبروك|فزت|فزنا|نجحت|تخرجت|عيد ميلاد|انتصار|🎉|🏆|"
        r"\b(congrats|congratulations|i won|we won|birthday|passed)\b")),
    ("❤️", re.compile(
        r"احبك|اعشقك|انت الافضل|افضل بوت|اسطوري|رهيب|مبدع|عبقري|"
        r"❤️|😍|🥰|\b(love you|best bot|amazing|awesome|legend)\b")),
    ("🙏", re.compile(
        r"شكرا|مشكور|يعطيك العافيه|تسلم|جزاك الله|🌹|🙏|"
        r"\b(thanks|thank you|thx)\b")),
    ("🐱", re.compile(
        r"\b(?:ال)?(قطه|قطو|بسه|كلب|حصان|عصفور|بطه)\b|🐱|🐶|"
        r"\b(cat|kitten|dog|puppy|horse)\b")),
    ("🤔", re.compile(
        r"\?\s*$|؟\s*$|^(وش|ايش|ليش|كيف|متى|وين|من|هل)\b|"
        r"^(what|why|how|when|where|who|is|are|can)\b")),
]

ALWAYS_EMOJIS = {"🎨", "🔎", "🛡️"}


def pick_reaction(text):
    """Emoji for a message, or None when nothing clearly matches."""
    normalized = normalize(text)
    if not normalized:
        return None
    for emoji, pattern in _RULES:
        if pattern.search(normalized):
            return emoji
    return None


class ReactionGate:
    """Chance roll + per-user cooldown for sentiment reactions."""

    def __init__(self, chance=0.7, cooldown_seconds=60, rng=None, clock=None):
        self.chance = max(0.0, min(1.0, float(chance)))
        self.cooldown = max(0.0, float(cooldown_seconds))
        self.rng = rng or random.random
        self.clock = clock or time.monotonic
        self._last = {}

    def should_react(self, user_id, emoji):
        if not emoji:
            return False
        if emoji in ALWAYS_EMOJIS:
            return True
        now = self.clock()
        if now - self._last.get(user_id, -1e18) < self.cooldown:
            return False
        if self.rng() >= self.chance:
            return False
        self._last[user_id] = now
        return True


# ------------------------------------------------------- explicit requests
# «سوي لي رياكشن» / «حط رياكشن قلب» / «حط ❤️» / «تفاعل مع رسالتي» /
# "react to my message" — the user is ASKING for a reaction, so the bot
# must actually add it (no chance roll, no cooldown, no LLM refusal).
_NAMED_EMOJIS = [
    ("💔", r"قلب مكسور|broken heart"),
    ("❤️", r"\bو?قلب\b|\bو?قلوب\b|\bheart\b|\blove\b"),
    ("🔥", r"\bو?نار\b|\bو?لهب\b|\bfire\b|\bflame\b"),
    ("😂", r"\bو?ضحك\b|\bو?ضحكه\b|\blaugh\b|\bfunny\b"),
    ("👍", r"\bلايك\b|\bاعجاب\b|\bthumbs up\b|\blike\b"),
    ("👎", r"\bديسلايك\b|\bthumbs down\b|\bdislike\b"),
    ("⭐", r"\bنجمه\b|\bstar\b"),
    ("🌹", r"\bورده\b|\bورد\b|\brose\b"),
    ("👏", r"\bتصفيق\b|\bclap\b"),
    ("🎉", r"\bاحتفال\b|\bparty\b|\bcelebrat\w*\b"),
    ("🐱", r"\bقطه\b|\bcat\b"),
    ("💀", r"\bجمجمه\b|\bskull\b"),
    ("🙏", r"\bدعاء\b|\bpray\w*\b"),
    ("😍", r"\bعيون قلب\b|\bheart eyes\b"),
]
# Unicode emoji (incl. ZWJ / variation-selector sequences) + Discord
# custom emoji <:name:id> / <a:name:id>.
_EMOJI_RE = re.compile(
    r"<a?:\w{2,32}:\d{5,}>|"
    r"[\U0001F300-\U0001FAFF☀-➿⬀-⯿]"
    r"(?:️|‍[\U0001F300-\U0001FAFF☀-➿⬀-⯿]️?)*"
)
_REACTION_NOUN = r"(?:رياكشنات|رياكشن|تفاعل|ايموجي|reactions?|emoji)"
_REACTION_VERBS = (
    r"(?:سو|سوي|حط|حطي|ضيف|اضف|اعطني|عطني|عطيني|اعطيني|ابي|ابغى|ابغا|"
    r"بدي|ودي|هات|جيب|ارسل|ابعث|add|give|put|drop|send)"
)
# «سوي لي رياكشن» / «حط رياكشن قلب» / "add a heart reaction"
_NAMED_WORDS = (
    r"(?:قلب|قلوب|نار|ضحك|لايك|نجمه|ورده|تصفيق|احتفال|"
    r"heart|fire|laugh|like|star|rose|clap|party)"
)
_REACTION_REQUEST = re.compile(
    rf"\b{_REACTION_VERBS}\b\s*(?:لي|me)?\s*"
    rf"(?:an?\s+|the\s+)?(?:{_NAMED_WORDS}\s+)?(?:ال)?{_REACTION_NOUN}\b|"
    # «حط لايك» / «عطني قلب»: verb + named emoji, no noun.
    rf"\b{_REACTION_VERBS}\b\s*(?:لي|me)?\s*(?:an?\s+)?{_NAMED_WORDS}\b"
)
# «تقدر تحط رياكشن؟» / «ممكن تسوي لي رياكشن» / "can you react to this"
_REACTION_POLITE = re.compile(
    r"\b(?:تقدر|تقدرين|ممكن|لو سمحت|تكفى|ابغاك|ابيك|can you|could you|please)\b"
    r"[^.!؟?]{0,30}?"
    rf"\b(?:تحط|تسوي|تضيف|تتفاعل|react|add|put|drop)\b"
    rf"[^.!؟?]{{0,25}}?(?:{_REACTION_NOUN}|رسالتي|معي|my message|this|to me)\b"
)
# «تفاعل مع رسالتي» / «تفاعل معي» / "react to my message" / "react with 🔥"
_REACTION_TAFA3UL = re.compile(
    r"\b(?:تفاعل|تفاعلي)\b\s*(?:مع|على|ب)?\s*"
    r"(?:رسالتي|رسالتي ذي|هذي|ذي|معي|قلب|نار|ضحك)?\b|"
    r"\breact\b\s*(?:to|on|with)?\s*(?:my message|this|me|heart|fire)?\b"
)
# «رياكشن قلب» / «رياكشنات» bare, or noun + named/unicode emoji.
_REACTION_BARE = re.compile(
    rf"^(?:ال)?{_REACTION_NOUN}\b"
)
# «حط ❤️» — verb + emoji with no noun at all.
_VERB_EMOJI = re.compile(
    rf"\b{_REACTION_VERBS}\b\s*(?:لي|me)?\s*"
)
_REACTION_NEGATIVE = re.compile(
    r"\b(?:لا|لات|ما ابغى|ما ابي|مو لازم|بدون)\s+"
    r"(?:تحط|تسوي|تضيف|تتفاعل|رياكشن|تفاعل)\b|"
    r"\b(?:وش|ايش|ما|ماذا|شنو)\s+معنى\b|معنى\s+كلمه|"
    r"\bكيف\s+(?:اسوي|احط|اضيف|اتفاعل)\b|"
    r"\b(?:اشرح|علمني|وش يعني)\b[^.!؟?]{0,20}(?:رياكشن|تفاعل)|"
    r"\b(?:don't|do not|never|no need to|without)\s+(?:react|add|put)\b|"
    r"\bhow (?:do|to) (?:i )?(?:react|add a reaction)\b|"
    r"\bwhat (?:does|is) (?:a )?reaction\b"
)
_REACTION_CODE = re.compile(
    r"\b(?:كود|برمجه|برنامج|python|javascript|discord\.py|api|function|"
    r"سكريبت|script|code)\b"
)
_DEFAULT_REACTIONS = ["❤️", "🔥", "😂"]


def _extract_emojis(raw, normalized):
    """Requested emojis in order: unicode/custom first, then named."""
    found = []
    for match in _EMOJI_RE.finditer(raw):
        emoji = match.group(0)
        # Normalise bare ❤ to ❤️ so Discord renders it as a reaction.
        if emoji == "❤":
            emoji = "❤️"
        if emoji not in found:
            found.append(emoji)
    for emoji, pattern in _NAMED_EMOJIS:
        if emoji not in found and re.search(pattern, normalized):
            found.append(emoji)
    return found[:5]


def detect_reaction_request(text):
    """Emojis to add for an explicit reaction request, else None.

    «سوي لي رياكشن» -> ['❤️']; «رياكشنات» -> a few defaults;
    «حط رياكشن قلب ونار» -> ['❤️', '🔥']; «حط ❤️» -> ['❤️'].
    Meta/negative/code messages («وش معنى رياكشن؟», «لا تحط رياكشن»,
    «اكتب كود رياكشن») stay normal chat.
    """
    raw = str(text or "")
    normalized = normalize(raw)
    if not normalized:
        return None
    if _REACTION_NEGATIVE.search(normalized):
        return None
    if _REACTION_CODE.search(normalized) and re.search(
            r"(اكتب|سو|اصنع|write|create|make)", normalized):
        return None
    # Server admin wins: «سو روم اسمه رياكشنات» creates a channel.
    if re.search(r"\b(?:روم|كاتقوري|رول|سيرفر|channel|category|role|server)\b",
                 normalized) and not re.search(
                     r"(?:على|مع)\s+(?:رسالتي|معي)", normalized):
        if not _REACTION_TAFA3UL.search(normalized):
            return None

    emojis = _extract_emojis(raw, normalized)
    plural = bool(re.search(r"رياكشنات|\breactions\b", normalized))
    matched = bool(
        _REACTION_REQUEST.search(normalized)
        or _REACTION_POLITE.search(normalized)
        or _REACTION_TAFA3UL.search(normalized)
        or _REACTION_BARE.search(normalized)
        # «حط ❤️» / «عطني 🔥🔥»: request verb directly before an emoji.
        or (emojis and _VERB_EMOJI.search(normalized)
            and _EMOJI_RE.search(raw)
            and _VERB_EMOJI.search(normalized).end()
            <= _EMOJI_RE.search(raw).start() + 12)
    )
    if not matched:
        return None
    if not emojis:
        return list(_DEFAULT_REACTIONS) if plural else ["❤️"]
    if plural and len(emojis) < 3:
        for emoji in _DEFAULT_REACTIONS:
            if emoji not in emojis:
                emojis.append(emoji)
            if len(emojis) >= 3:
                break
    return emojis[:5]
