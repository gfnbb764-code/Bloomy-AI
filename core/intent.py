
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
    "سو|سوي|اصنع|انشئ|انشي|انشا|ولد|ارسم|صمم|اعمل|جهز|ابغى|ابي|عطني|وريني|"
    "ورني|هات|create|generate|draw|make|design|paint|render"
)
_STRONG_IMAGE_VERBS = "ارسم|صمم|draw|paint|design|render"
_IMAGE_WITH_NOUN = re.compile(
    rf"\b({_IMAGE_VERBS})\b\s*(?:لي|me)?\s*(?:an?\s+|the\s+)?"
    rf"({_IMAGE_NOUNS})\b\s*(?:ل|عن|فيها|of|for|about|:|-)?\s*(.*)"
)
_IMAGE_STRONG = re.compile(
    rf"\b({_STRONG_IMAGE_VERBS})\b\s*(?:لي|me)?\s+(.+)"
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


def _detect_image(text, has_attachment):
    match = _IMAGE_WITH_NOUN.search(text)
    if match:
        noun, rest = match.group(2), _clean_prompt(match.group(3))
        prompt = f"{noun} {rest}".strip() if noun in _KEEP_NOUN else rest
        if has_attachment and not re.search(r"\b(جديده|ثانيه|اخرى|new|another)\b", text):
            return None  # probably about the attached image; stay chat
        if _is_vague(rest):
            return Intent("image_clarify", reason="image request without subject")
        return Intent("image", prompt=prompt, reason="generation verb + image noun")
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


def detect_intent(text, has_attachment=False, auto_image=True, auto_search=True):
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
    image = _detect_image(normalized, has_attachment) if auto_image else None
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
