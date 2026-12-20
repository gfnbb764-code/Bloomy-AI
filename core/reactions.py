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
