"""Natural-language intent detection for BloomyAI.

Pure, offline heuristics (Arabic + English) so normal chat messages like
«سو صورة قطة في الفضاء» or «وش آخر أخبار اليوم؟» trigger the existing
FLUX image generation / ddgs web search without needing /imagine or
/search. Ambiguous messages stay normal chat (an optional cheap LLM
classification can be enabled with AUTO_INTENT_LLM=true).
"""
import json
import re
from dataclasses import dataclass


@dataclass
class Intent:
    # chat | image | image_clarify | search | search_clarify
    kind: str = "chat"
    prompt: str = ""          # image prompt (kind=image)
    query: str = ""           # search query (kind=search)
    uncertain: bool = False   # keyword present but no clear pattern
    reason: str = ""

    @property
    def actionable(self):
        return self.kind in ("image", "image_clarify", "search", "search_clarify")


@dataclass
class AutoResult:
    kind: str                 # image | text
    text: str = ""
    image_bytes: bytes = None
    caption: str = ""
    generated: bool = False   # an image was actually generated
    searched: bool = False    # web search actually ran and fed the answer


_DIACRITICS = re.compile(r"[ً-ٰٟـ]")


def normalize(text):
    """Lowercase + unify Arabic letter variants for matching/extraction."""
    text = str(text or "").lower()
    text = _DIACRITICS.sub("", text)
    # Keep ى/ئ/ؤ so extracted prompts stay natural («على», «رائد»).
    for src, dst in (("إ", "ا"), ("أ", "ا"), ("آ", "ا"), ("ٱ", "ا"),
                     ("ة", "ه")):
        text = text.replace(src, dst)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- negatives
_NEGATION = re.compile(
    r"\b(لا|لات|ما ابغى|ما ابي|مو لازم|بدون)\s+"
    r"(تسوي|ترسم|تولد|تصنع|تنشي|تعمل|تصمم|تبحث|تدور|صوره|بحث)\b"
    r"|\b(don'?t|do not|never|no need to|without)\s+"
    r"(draw|generate|create|make|search|image|picture)\b"
)
_META_QUESTION = re.compile(
    r"(وش|ايش|ما|ماذا|شنو)\s+معنى|معنى\s+كلمه|"
    r"كيف\s+(اسوي|ارسم|اصنع|اولد|تشتغل|يعمل|ابحث|ادور)|"
    r"هل\s+(تقدر|يمكنك|تستطيع)\s+(توليد|انشاء|صنع|رسم)\s+(الصور|صور)\b|"
    r"\b(what does|what is the meaning|how (do|to) (i )?(draw|generate|create|search)|"
    r"can you (generate|create|draw) images)\b"
)
_EXISTING_IMAGE = re.compile(
    r"(حلل|حلّل|اشرح|اوصف|وصف|قيم|رايك|وش في|ايش في|ما في|وش تشوف|"
    r"عدل|عدّل|غير|غيّر|مثلها|نفسها|ذي الصوره|هذي الصوره|الصوره ذي|"
    r"analyze|describe|explain|what('s| is) in (the|this) (image|picture)|"
    r"edit (the|this) (image|picture))\b.*(صوره|رسمه|image|picture|photo)?"
)
_CODE_CONTEXT = re.compile(
    r"\b(كود|برمجه|برنامج|python|javascript|typescript|api|function|"
    r"سكريبت|script|code)\b"
)
_TIME_QUESTION = re.compile(
    r"كم\s+الساعه|وش\s+(اليوم|التاريخ)|what (time|day|date)|"
    r"what'?s the (time|date)"
)
_MATH_PRICE = re.compile(r"=|اشتريت|عندي\s+\d|ريال\s+كم|كم\s+المجموع")

# ------------------------------------------------------------------- image
_IMAGE_NOUNS = (
    "صوره|رسمه|لوحه|بوستر|ملصق|خلفيه|شعار|ايقونه|تصميم|انفوجرافيك|افتار|"
    "image|picture|photo|artwork|drawing|painting|poster|logo|wallpaper|"
    "icon|avatar|illustration"
)
# Nouns that are part of the requested artwork itself (keep in the prompt).
_KEEP_NOUN = {"لوحه", "بوستر", "ملصق", "خلفيه", "شعار", "ايقونه", "تصميم",
              "انفوجرافيك", "افتار", "poster", "logo", "wallpaper", "icon",
              "avatar", "artwork", "painting", "illustration"}
_IMAGE_VERBS = (
    "سو|سوي|اصنع|انشئ|انشي|انشا|ولد|ارسم|صمم|اعمل|جهز|"
    "ابغى|ابي|ابغا|بدي|ودي|نفسي في|عطني|عطيني|اعطني|اعطيني|"
    "وريني|ورني|فرجيني|هات|جيب|ارسل|ابعث|"
    "create|generate|draw|make|design|paint|render|"
    "give|show|send"
)
_STRONG_IMAGE_VERBS = "ارسم|صمم|draw|paint|design|render"
# Verbs that imply an image even without an image noun in a polite phrase
# («تقدر ترسم تنين؟»). Generic creation verbs (تصنع/تسوي/create/make) do
# NOT: «تقدر تصنع لي رومات؟» is server management, not FLUX.
_IMPLICIT_IMAGE_VERBS = {
    "ترسم", "تصمم", "تولد", "draw", "design", "paint", "render", "generate",
}
# Server-management objects. Without an explicit image noun these always
# win over image intent («سو لي روم», «اصنع رول», «صمم لي سيرفر»).
_SERVER_OBJECTS = re.compile(
    r"\b(روم|رومات|قناه|قنوات|كاتقوري|كاتقوريات|كاتيجوري|قسم|اقسام|"
    r"رول|رولات|رتبه|رتب|سيرفر|سيرفرات|صلاحيه|صلاحيات|"
    r"channels?|rooms?|categor(?:y|ies)|roles?|servers?|permissions?)\b"
)
_EXPLICIT_IMAGE_NOUN = re.compile(rf"\b(?:ال)?({_IMAGE_NOUNS})\b")
# «عطيني صورة قطة» / "give me a picture of a cat" / «ابي احلى صورة قطة»
_IMAGE_WITH_NOUN = re.compile(
    rf"\b({_IMAGE_VERBS})\b\s*(?:لي|me)?\s*"
    rf"(?:اشوف\s+|احلى\s+|اجمل\s+|an?\s+|the\s+)?"
    rf"(?:ال)?({_IMAGE_NOUNS})\b\s*(?:ل|عن|فيها|of|for|about|:|-)?\s*(.*)"
)
# «ابغاك تسوي لي صورة قطة» / «ممكن تسوي صورة قطة؟» / "can you draw a cat"
_IMAGE_REQUEST_PHRASE = re.compile(
    r"\b(?:ابغاك|ابيك|ممكن|تقدر|تقدرين|لو سمحت|تكفى|"
    r"can you|could you|please)\b[^.!؟?]{0,30}?"
    rf"\b(تسوي|ترسم|تولد|تصنع|تصمم|تعطيني|تعطني|"
    rf"draw|generate|create|make|design|paint|render|give|show|send)\b"
    rf"\s*(?:لي|me)?\s*(?:an?\s+|the\s+)?(?:ال)?({_IMAGE_NOUNS})?\b"
    rf"\s*(?:ل|عن|فيها|of|for|about|:|-)?\s*(.+)"
)
# Bare noun request: «صورة قطة لطيفة» / «ممكن صورة قطة؟» / "picture of a cat"
_IMAGE_BARE = re.compile(
    rf"^(?:ممكن\s+|لو سمحت\s+|please\s+)?(?:ال)?({_IMAGE_NOUNS})\b"
    rf"\s*(?:ل|عن|فيها|of|for|about|:|-)?\s+(.+)"
)
_IMAGE_STRONG = re.compile(
    rf"\b({_STRONG_IMAGE_VERBS})\b\s*(?:لي|me)?\s+(.+)"
)
# Follow-up asking for the thing as a file: «عطيني اياها كملف» / «ابيها كملف»
_FILE_FOLLOWUP = re.compile(
    r"\b(?:عطيني|عطني|اعطيني|اعطني|ابيها|ابغاها|ابغاه|ابيه|هاتها|هاته|"
    r"ارسلها|ارسله|ابعثها|ابعثه|وريني اياها|وريني اياه|"
    r"send it|give it to me|send me it)\b"
    r"[^.!؟?]{0,20}?\b(?:كملف|ملف|اياها|اياه|as a file|file)\b"
    r"|^\s*(?:كملف|ارسلها كملف|ابعثها كملف|as a file)\s*[.!؟?]*$"
)
_DEMONSTRATIVE_REST = re.compile(
    r"^(ذي|هذي|هذه|ذا|هذا|المرفقه|المرفق|اللي ارسلتها|اللي فوق|"
    r"this|that|attached)\b"
)
_GENERIC_PROMPT_WORDS = {
    "حلوه", "جميله", "حلو", "جميل", "شي", "شيء", "اي", "حاجه", "جديده",
    "ثانيه", "اخرى", "مميزه", "رائعه", "رهيبه", "اسطوريه", "cool", "nice",
    "something", "anything", "new", "another", "a", "an", "the", "لي",
}


def _clean_prompt(raw):
    prompt = normalize(raw).strip(" .،,!؟?:;-–—\"'«»()[]")
    prompt = re.sub(r"^(لو سمحت|تكفى|please)\s+", "", prompt)
    prompt = re.sub(r"\s+(لو سمحت|تكفى|please)$", "", prompt)
    prompt = re.sub(r"^(ل|عن|of|for|about)\s+", "", prompt)
    prompt = re.sub(r"^(a|an|the)\s+", "", prompt)
    return prompt.strip(" .،,!؟?:;-–—\"'«»()[]")


def _is_vague(prompt):
    words = [w for w in re.split(r"\s+", prompt) if w]
    return not words or all(w in _GENERIC_PROMPT_WORDS for w in words)


def _image_intent(noun, rest, text, has_attachment, reason):
    rest = _clean_prompt(rest)
    if _DEMONSTRATIVE_REST.search(rest):
        return None  # «وريني الصورة ذي» = the existing one, not a new image
    if has_attachment and not re.search(r"\b(جديده|ثانيه|اخرى|new|another)\b", text):
        return None  # probably about the attached image; stay chat
    prompt = f"{noun} {rest}".strip() if noun in _KEEP_NOUN else rest
    if _is_vague(rest):
        return Intent("image_clarify", reason="image request without subject")
    return Intent("image", prompt=prompt, reason=reason)


def _history_texts(history):
    texts = []
    for item in history or []:
        if isinstance(item, dict):
            content = str(item.get("content", "")).strip()
            if content:
                texts.append((str(item.get("role", "")), content))
        elif isinstance(item, str) and item.strip():
            texts.append(("", item.strip()))
    return texts


def _subject_from_history(history):
    """Last image subject mentioned, for «عطيني اياها كملف» follow-ups."""
    for role, content in reversed(_history_texts(history)[-12:]):
        generated = re.search(r"\[تم توليد صورة:\s*(.+?)\]", content)
        if generated:
            return _clean_prompt(generated.group(1))
        fake = extract_fake_subject(content)
        if fake and not _is_vague(fake):
            return fake
        if role in ("user", ""):
            intent = _detect_image(normalize(content), False)
            if intent and intent.kind == "image" and intent.prompt:
                return intent.prompt
    return ""


def _detect_image(text, has_attachment, history=None):
    # Server objects beat image intent unless an image noun is explicit:
    # «تقدر تصنع لي رومات يا كلب؟» / «صمم لي سيرفر» are never FLUX prompts,
    # while «اصنع صورة روم» still is.
    if _SERVER_OBJECTS.search(text) and not _EXPLICIT_IMAGE_NOUN.search(text):
        return None
    # Follow-up: «عطيني اياها كملف» after an image request/offer.
    if _FILE_FOLLOWUP.search(text):
        subject = _subject_from_history(history)
        if subject and not _is_vague(subject):
            return Intent("image", prompt=subject,
                          reason="file follow-up, subject from history")
        return Intent("image_clarify",
                      reason="file follow-up without known subject")
    match = _IMAGE_WITH_NOUN.search(text)
    if match:
        return _image_intent(match.group(2), match.group(3), text,
                             has_attachment, "request verb + image noun")
    match = _IMAGE_REQUEST_PHRASE.search(text)
    if match:
        verb, noun, rest = match.group(1), match.group(2), match.group(3)
        if not noun and verb not in _IMPLICIT_IMAGE_VERBS:
            # «تقدر تصنع لي كرسي/رومات؟» — a generic creation verb with no
            # image noun is not an image request, whatever the object is.
            return None
        return _image_intent(noun or "صوره", rest, text,
                             has_attachment, "polite request phrase")
    match = _IMAGE_BARE.search(text)
    if match:
        return _image_intent(match.group(1), match.group(2), text,
                             has_attachment, "bare image noun request")
    match = _IMAGE_STRONG.search(text)
    if match:
        prompt = _clean_prompt(match.group(2))
        prompt = re.sub(r"^(لي|me)\s+", "", prompt)
        if has_attachment and not re.search(r"\b(جديده|ثانيه|اخرى|new|another)\b", text):
            return None
        if _is_vague(prompt):
            return Intent("image_clarify", reason="draw verb without subject")
        return Intent("image", prompt=prompt, reason="strong draw/design verb")
    return None


# ------------------------------------------------------------------ search
_SEARCH_EXPLICIT = re.compile(
    r"\b(ابحث|ابحثي|دور|فتش|شوف لي في النت|شوف النت|search|google|look up|"
    r"find online|find on the web)\b\s*(?:لي|for)?\s*(?:عن|على|في|about)?\s*(.*)"
)
_SEARCH_RECENCY = [
    (re.compile(r"(اخر|احدث)\s+اخبار|اخبار\s+(اليوم|الان|حاليا)|"
                r"\b(latest|breaking)\s+news\b|\bnews\s+today\b"), "news"),
    (re.compile(r"(كم|وش|ايش|ما)\s+سعر|سعر\s+.+\s+(اليوم|الان|حاليا)|"
                r"\b(price of|current price|how much is)\b"), "price"),
    (re.compile(r"(طقس|حاله الجو|درجه الحراره).*(اليوم|بكره|الان|حاليا|في)|"
                r"وش\s+(الطقس|الجو)|"
                r"\b(weather|temperature)\s+(today|tomorrow|now|in)\b"), "weather"),
    (re.compile(r"نتيجه\s+مباراه|من\s+فاز|متى\s+مباراه|موعد\s+مباراه|"
                r"\b(who won|match result|when is the match)\b"), "sports"),
    (re.compile(r"متى\s+(ينزل|يصدر|يبدا|يفتح)|موعد\s+اصدار|تاريخ\s+اصدار|"
                r"\b(release date|when does .+ come out|when is .+ released)\b"),
     "release"),
    (re.compile(r"\b(latest|current|today'?s|up to date)\b.*"
                r"\b(price|news|version|update|score|weather)\b"), "latest"),
    (re.compile(r"(وش|ايش|ما|كم)\s+(هو|هي)?\s*(عدد سكان|عاصمه|عاصمة|رئيس|ملك|اغنى|أغنى|اكبر|أكبر|اطول|أطول)|"
                r"\b(who is the (president|king|ceo)|population of|capital of|richest|tallest|largest)\b"),
     "factual"),
    (re.compile(r"(اليوم|الان|حاليا|هالسنه|هالسنة|2026|2027).*(كم|وش|ايش|من)|"
                r"\b(current|today|now|2026|2027)\b.*\b(who|what|how much|when)\b"),
     "current"),
    (re.compile(r"(اخر|احدث)\s+(اصدار|تحديث|نسخه|نسخة)|\b(latest|newest)\s+(version|update|release)\b"),
     "version"),
]
_GENERIC_QUERY_WORDS = _GENERIC_PROMPT_WORDS | {"عن", "على", "في", "about", "for"}


def _detect_search(text):
    match = _SEARCH_EXPLICIT.search(text)
    if match:
        query = _clean_prompt(match.group(2))
        words = [w for w in query.split() if w]
        if not words or all(w in _GENERIC_QUERY_WORDS for w in words):
            return Intent("search_clarify", reason="search verb without topic")
        return Intent("search", query=query, reason="explicit search request")
    for pattern, reason in _SEARCH_RECENCY:
        if pattern.search(text):
            if reason == "price" and _MATH_PRICE.search(text):
                continue
            return Intent("search", query=text, reason=f"recency: {reason}")
    return None


_UNCERTAIN_HINT = re.compile(
    r"صوره|رسم|ابحث|بحث|اخبار|سعر|النت|الانترنت|"
    r"\b(image|picture|draw|search|latest|news)\b"
)


def detect_intent(text, has_attachment=False, auto_image=True, auto_search=True,
                  history=None):
    """Classify a normal chat message. Ambiguous -> chat (uncertain flag)."""
    normalized = normalize(text)
    if not normalized:
        return Intent()
    if _NEGATION.search(normalized) or _META_QUESTION.search(normalized):
        return Intent(reason="negation/meta question")
    if _TIME_QUESTION.search(normalized):
        return Intent(reason="time/date question")
    if has_attachment and _EXISTING_IMAGE.search(normalized):
        return Intent(reason="discussing/analyzing attached image")
    if _CODE_CONTEXT.search(normalized) and re.search(
            r"(اكتب|سو|اصنع|write|create|make).*(كود|برنامج|code|script|api)",
            normalized):
        return Intent(reason="code request, not image generation")

    # Explicit search wins over a bare image noun («ابحث عن صورة قطة»),
    # but a generation verb wins over everything («سو صورة...»).
    image = (_detect_image(normalized, has_attachment, history=history)
             if auto_image else None)
    search = _detect_search(normalized) if auto_search else None
    if image and search:
        explicit_search_first = (
            search.reason == "explicit search request"
            and not re.search(rf"\b({_IMAGE_VERBS})\b", normalized.split("ابحث")[0])
        )
        return search if explicit_search_first else image
    if image:
        return image
    if search:
        return search
    if _UNCERTAIN_HINT.search(normalized):
        return Intent(uncertain=True, reason="keyword without clear pattern")
    return Intent()


def parse_llm_intent(raw, original_text):
    """Parse the optional classifier reply (JSON) into an Intent."""
    try:
        match = re.search(r"\{.*\}", str(raw or ""), re.S)
        data = json.loads(match.group(0)) if match else {}
    except (json.JSONDecodeError, AttributeError):
        return Intent(reason="llm classifier unparsable")
    kind = str(data.get("kind", "chat")).strip().lower()
    if kind == "image":
        original = normalize(original_text)
        if _SERVER_OBJECTS.search(original) \
                and not _EXPLICIT_IMAGE_NOUN.search(original):
            return Intent(reason="llm classifier overruled: server object")
        prompt = _clean_prompt(data.get("prompt") or "")
        if _is_vague(prompt):
            return Intent("image_clarify", reason="llm classifier")
        return Intent("image", prompt=prompt, reason="llm classifier")
    if kind == "search":
        query = _clean_prompt(data.get("query") or original_text)
        if not query:
            return Intent("search_clarify", reason="llm classifier")
        return Intent("search", query=query, reason="llm classifier")
    return Intent(reason="llm classifier: chat")


# ------------------------------------------------------- fake attachments
# The LLM sometimes hallucinates an attachment instead of the bot layer
# generating a real image: «تفضل، هذي صورة القطة على شكل ملف cat.png:
# ![cat.png](attachment://cat.png)». Never send that to Discord.
_FAKE_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_FAKE_ATTACHMENT_LINK = re.compile(r"attachment://\S+")
_FAKE_CLAIM = re.compile(
    r"على شكل ملف|كملف|جاهزه للتحميل|جاهز للتحميل|للتحميل بصيغه|"
    r"الصوره مرفقه|الملف مرفق|مرفقه لك|ارفقت لك|ارسلت لك الصوره|"
    r"ذي صورتك|هذي صورتك|تفضل.*\b(png|jpg|jpeg|webp)\b|"
    r"here'?s (the|your) (image|picture|file)|attached (is|file|image)|"
    r"i'?ve attached|download (the|your) (image|file)"
)


def has_fake_attachment(text, user_attached_image=False):
    """True if outgoing AI text pretends a file/image is attached."""
    raw = str(text or "")
    if _FAKE_ATTACHMENT_LINK.search(raw) or _FAKE_MARKDOWN_IMAGE.search(raw):
        return True
    if user_attached_image:
        # The user really did attach an image; «المرفقة» may be legit.
        return False
    return bool(_FAKE_CLAIM.search(normalize(raw)))


def extract_fake_subject(text):
    """Subject from a fake attachment claim (alt/filename/«صورة القطة»)."""
    raw = str(text or "")
    match = re.search(r"!\[([^\]]*)\]\(([^)]*)\)", raw)
    candidates = []
    if match:
        candidates += [match.group(1), match.group(2)]
    candidates += re.findall(r"\b([\w\u0600-\u06FF][\w\u0600-\u06FF_-]*)\."
                             r"(?:png|jpg|jpeg|webp|gif)\b", raw, re.I)
    for candidate in candidates:
        stem = re.sub(r"attachment://", "", str(candidate))
        stem = re.sub(r"\.(png|jpg|jpeg|webp|gif)$", "", stem, flags=re.I)
        stem = _clean_prompt(stem.replace("_", " ").replace("-", " "))
        stem = re.sub(r"^(bloomy image|image|picture|photo|file|ملف|صوره)\s*",
                      "", stem).strip()
        if stem and not _is_vague(stem):
            return stem
    normalized = normalize(raw)
    match = re.search(
        r"(?:صوره|رسمه|لوحه)\s+(?:ال)?([\w\u0600-\u06FF]+"
        r"(?:\s+[\w\u0600-\u06FF]+){0,3})", normalized)
    if match:
        subject = _clean_prompt(match.group(1))
        subject = re.sub(r"\s+(على شكل|كملف|جاهزه|جاهز|بصيغه|مرفقه).*$",
                         "", subject).strip()
        if subject and not _is_vague(subject) \
                and not _DEMONSTRATIVE_REST.search(subject):
            return subject
    return ""


def strip_fake_attachment(text):
    """Remove fake markdown/links and claim sentences from AI text."""
    cleaned = _FAKE_MARKDOWN_IMAGE.sub("", str(text or ""))
    cleaned = _FAKE_ATTACHMENT_LINK.sub("", cleaned)
    kept = []
    for line in cleaned.splitlines():
        if _FAKE_CLAIM.search(normalize(line)):
            continue
        kept.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


async def guard_fake_attachment(answer, *, generate_image, user_text="",
                                history=None, user_attached_image=False):
    """Intercept a hallucinated attachment; generate the real image.

    Returns None when the answer is clean, else an AutoResult: a real
    image (kind=image) or honest text with the fake claim stripped.
    """
    if not has_fake_attachment(answer, user_attached_image):
        return None
    subject = extract_fake_subject(answer)
    if not subject or _is_vague(subject):
        intent = _detect_image(normalize(user_text), False, history=history)
        if intent and intent.kind == "image":
            subject = intent.prompt
    if not subject or _is_vague(subject):
        subject = _subject_from_history(history)
    if not subject or _is_vague(subject):
        return AutoResult("text", text=(
            "أعتذر، ما أرسلت صورة فعليًا 🙏 صف لي الصورة اللي تبغاها "
            "وأولّدها لك الحين، مثلاً: «سو صورة قطة لطيفة»."
        ))
    try:
        image_bytes = await generate_image(subject)
    except Exception as exc:
        error = str(exc) if isinstance(exc, RuntimeError) and str(exc) else \
            "تعذّر توليد الصورة حالياً."
        rest = strip_fake_attachment(answer)
        text = f"⚠️ {error} ما فيه ملف مرفق فعليًا، جرّب تطلب الصورة مرة ثانية."
        if rest:
            text += "\n\n" + rest
        return AutoResult("text", text=text)
    return AutoResult(
        "image", image_bytes=image_bytes, generated=True,
        caption=f"🎨 تفضل، ذي صورتك فعليًا: {subject}"[:1900],
    )


def format_search_prompt(query, results):
    formatted = []
    for i, item in enumerate(results, 1):
        title = str(item.get("title", "بدون عنوان"))[:240]
        body = str(item.get("body", ""))[:900]
        url = str(item.get("href", ""))[:500]
        formatted.append(f"[{i}] {title}\n{body}\nالمصدر: {url}")
    return (
        "أجب عن سؤال المستخدم اعتماداً على نتائج البحث التالية فقط قدر الإمكان. "
        "اكتب بلغة المستخدم، لخّص المعلومات بوضوح، لا تخترع حقائق، "
        "وضع روابط المصادر كما هي في نهاية الإجابة. إذا كانت النتائج غير كافية فقل ذلك.\n\n"
        f"سؤال البحث: {query}\n\nنتائج الويب:\n" + "\n\n".join(formatted)
    )


async def execute_auto_intent(intent, original_text, *, generate_image,
                              fetch_web_results, build_answer):
    """Run an actionable intent through injected callbacks (mockable).

    generate_image(prompt) -> bytes
    fetch_web_results(query) -> list[dict]
    build_answer(prompt, save_history) -> str
    """
    if intent.kind == "image_clarify":
        return AutoResult("text", text=(
            "أكيد! وش الصورة اللي تبغاها؟ صفها لي، مثلاً: "
            "«سو صورة قطة رائدة فضاء على القمر» 🎨"
        ))
    if intent.kind == "search_clarify":
        return AutoResult("text", text=(
            "أكيد، أبحث لك عن وش بالضبط؟ اكتب الموضوع، مثلاً: "
            "«ابحث عن سعر الدولار اليوم» 🔎"
        ))
    if intent.kind == "image":
        try:
            image_bytes = await generate_image(intent.prompt)
            return AutoResult(
                "image", image_bytes=image_bytes, generated=True,
                caption=f"🎨 تم! ذي صورتك: {intent.prompt}"[:1900],
            )
        except Exception as exc:
            error = str(exc) if isinstance(exc, RuntimeError) and str(exc) else \
                "تعذّر توليد الصورة حالياً."
            try:
                answer = await build_answer(
                    "المستخدم طلب توليد صورة بهذا الوصف: «" + intent.prompt + "» "
                    "لكن توليد الصورة فشل. اعتذر باختصار، وصف له الصورة "
                    "المقصودة كتابةً، واقترح يجرب مرة ثانية بعد قليل.",
                    False,
                )
                return AutoResult("text", text=f"⚠️ {error}\n\n{answer}")
            except Exception:
                return AutoResult("text", text=f"⚠️ {error}")
    if intent.kind == "search":
        try:
            results = await fetch_web_results(intent.query)
        except Exception:
            results = None
        if results:
            answer = await build_answer(
                format_search_prompt(intent.query, results), False
            )
            return AutoResult("text", text=answer, searched=True)
        answer = await build_answer(
            original_text + "\n\n(ملاحظة داخلية: البحث في الويب غير متاح حالياً، "
            "فأجب من معرفتك واذكر أن المعلومة قد لا تكون محدثة.)",
            False,
        )
        return AutoResult(
            "text",
            text="⚠️ ما قدرت أبحث في الويب الحين، فذي إجابتي بدون بحث محدّث:\n\n" + answer,
        )
    return AutoResult("text", text="")
