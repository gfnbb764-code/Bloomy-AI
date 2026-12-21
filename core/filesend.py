"""BloomyAI 5.3 real file sending.

Live failure 2026-12-21: Hamoud said «عطني الملف مو الرسالة», the model
promised «راح أرسل لك ملف Main.java الآن» and sent nothing; «تمام» after
that got a generic reply and the file was forgotten. This module is the
deterministic layer that (a) detects a file request before the model,
(b) remembers the last code/content so a bare «عطني الملف» sends it as a
real discord.File, (c) intercepts any model claim/promise of sending a
file that has no attachment behind it, and (d) treats a short «تمام»
after an unfulfilled file promise as "send it now".
"""
import re
from dataclasses import dataclass

from core.intent import normalize

LANG_EXT = {
    "java": "Main.java", "python": "main.py", "py": "main.py",
    "javascript": "main.js", "js": "main.js", "typescript": "main.ts",
    "ts": "main.ts", "html": "index.html", "css": "style.css",
    "c": "main.c", "cpp": "main.cpp", "c++": "main.cpp",
    "csharp": "Program.cs", "c#": "Program.cs", "go": "main.go",
    "rust": "main.rs", "php": "index.php", "lua": "main.lua",
    "json": "data.json", "sql": "query.sql", "bash": "script.sh",
    "sh": "script.sh", "kotlin": "Main.kt", "swift": "main.swift",
    "dart": "main.dart", "xml": "data.xml", "yaml": "config.yaml",
    "yml": "config.yml", "markdown": "README.md", "md": "README.md",
    "text": "bloomy.txt", "txt": "bloomy.txt",
}
_FILENAME = re.compile(
    r"\b([\w\u0600-\u06FF][\w\u0600-\u06FF.-]*\."
    r"(?:java|py|js|ts|html|css|c|cpp|cs|go|rs|php|lua|json|sql|sh|kt|"
    r"swift|dart|xml|yaml|yml|md|txt|csv))\b", re.I)
_CODE_BLOCK = re.compile(r"```(\w+)?\s*\n(.*?)```", re.S)

_FILE_WORD = re.compile(r"ملف|كملف|مرفق|file|attachment")
# «عطني الملف مو الرسالة» / «ارسله كملف» / «ابغاه ملف» / "send it as a file"
_FILE_REQUEST = re.compile(
    r"(عطني|عطيني|اعطني|اعطيني|هات|جيب|ارسل|ارسله|ارسلها|ابعث|ابعثه|"
    r"ابغى|ابغا|ابي|ابغاه|ابيها|ابغاها|ودي|send|give|attach)"
    r"[^.!؟?]{0,30}?(الملف|ملف|كملف|مرفق|file|attachment)"
    r"|(الملف|كملف)\s+(مو|مش|بدل|بدال)\s+(الرساله|الكلام|النص)"
    r"|^\s*(كملف|الملف|as a file|the file)\s*[.!؟?]*$"
)
# Talking ABOUT files is not asking for one.
_FILE_META = re.compile(
    r"(وش|ايش|ما|ماذا)\s+(معنى|يعني)|كيف\s+(ارسل|افتح|انزل)\s+ملف|"
    r"ما\s+(ابغى|ابي)\s+ملف|لا\s+ترسل\s+ملف|"
    r"what does|how (do|to) (i )?(send|open) a file|don't send"
)
_IMAGE_WORD = re.compile(r"صوره|رسمه|لوحه|image|picture|photo|png|jpg|jpeg|webp")
_AFFIRMATION = re.compile(
    r"^\s*(تمام|تم|ايه|اي|طيب|اوكي|اوك|حاضر|يلا|هات|ارسله|ابعثه|ok|okay|yes|yep)"
    r"\s*[.!؟?😂👍]*\s*$"
)


@dataclass
class FileRequest:
    filename: str = ""       # explicit/inferred name, may be ""
    topic: str = ""          # what to generate when no content is known
    reason: str = ""


def _history_items(history):
    items = []
    for item in history or []:
        if isinstance(item, dict) and str(item.get("content", "")).strip():
            items.append((str(item.get("role", "")),
                          str(item["content"]).strip()))
        elif isinstance(item, str) and item.strip():
            items.append(("", item.strip()))
    return items


def extract_code(text):
    """(language, code) from the last fenced block, or ('', '')."""
    blocks = _CODE_BLOCK.findall(str(text or ""))
    if not blocks:
        return "", ""
    lang, code = blocks[-1]
    return (lang or "").lower(), code.strip("\n")


def last_content(history):
    """Last sendable content from history: (content, filename_hint).

    Prefers the newest assistant code block; falls back to a long
    assistant answer. Skips file-send markers and short chat.
    """
    for role, content in reversed(_history_items(history)[-16:]):
        if role not in ("assistant", ""):
            continue
        if content.startswith("[أرسلت ملف"):
            continue
        lang, code = extract_code(content)
        if code.strip():
            return code, LANG_EXT.get(lang, "bloomy.txt")
    for role, content in reversed(_history_items(history)[-16:]):
        if role not in ("assistant", ""):
            continue
        if content.startswith(("[أرسلت ملف", "[تم توليد صورة")):
            continue
        if len(content) >= 200 and not claims_file_send(content):
            return content, "bloomy.txt"
    return "", ""


def infer_filename(text, history=None, content=""):
    """Explicit name in the request/history, else by language, else txt."""
    for source in (text, content):
        m = _FILENAME.search(str(source or ""))
        if m:
            return m.group(1)
    for _role, item in reversed(_history_items(history)[-8:]):
        m = _FILENAME.search(item)
        if m:
            return m.group(1)
    lang, _code = extract_code(content)
    if lang in LANG_EXT:
        return LANG_EXT[lang]
    _c, hint = last_content(history)
    if hint and hint != "bloomy.txt":
        return hint
    t = normalize(text)
    for word, name in (("جافا", "Main.java"), ("java", "Main.java"),
                       ("بايثون", "main.py"), ("python", "main.py"),
                       ("جافا سكربت", "main.js"), ("javascript", "main.js")):
        if word in t:
            return name
    return "bloomy.txt"


def detect_file_request(text, history=None):
    """FileRequest or None. Image-as-file stays with the image path
    unless a code/text filename or known code content says otherwise."""
    t = normalize(text)
    if not t or _FILE_META.search(t):
        return None
    explicit = _FILENAME.search(str(text or ""))
    if not (_FILE_REQUEST.search(t) or explicit):
        return None
    if not _FILE_WORD.search(t) and not explicit:
        return None
    content, _hint = last_content(history)
    if _IMAGE_WORD.search(t) and not explicit and not extract_code(
            content)[1]:
        return None  # «عطيني اياها كملف» about a picture -> FLUX path
    if re.search(r"اياها|اياه", t) and not content and not explicit:
        return None  # demonstrative = the image; FLUX path owns it
    topic = ""
    if not content:
        # «اكتب كود جافا وارسله كملف» — generation topic is the request.
        topic = str(text or "").strip()
    return FileRequest(
        filename=infer_filename(text, history, content),
        topic=topic, reason="file request",
    )


# ------------------------------------------------------------ claim guard
_FILE_CLAIM = re.compile(
    r"(راح|سوف|ب|حا)\s*(ارسل|ابعث|ارفق)\s*(لك|لها|له)?\s*"
    r"(الملف|ملف|المرفق|مرفق)"
    r"|(ارسلت|بعثت|ارفقت|رفعت)\s*(لك)?\s*(الملف|ملف|المرفق)"
    r"|الملف\s+(مرفق|جاهز|وصل|ارسلته)"
    r"|مرفق\s+(لك|مع\s+الرساله)"
    r"|تم\s+(ارسال|رفع)\s+الملف"
    r"|i'?ll send (you )?(the|a) file|i (have|'ve) (sent|attached) "
    r"(the|a) file|the file is attached|here'?s the file"
)


def claims_file_send(text):
    """Model text promising/claiming a file with no attachment behind it."""
    return bool(_FILE_CLAIM.search(normalize(text)))


def strip_file_claim(text):
    kept = [line.rstrip() for line in str(text or "").splitlines()
            if not _FILE_CLAIM.search(normalize(line))]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def pending_file_promise(history):
    """True when the last assistant turn promised a file never sent."""
    for role, content in reversed(_history_items(history)[-6:]):
        if role in ("assistant", ""):
            if content.startswith("[أرسلت ملف"):
                return False
            return claims_file_send(content)
    return False


def is_affirmation(text):
    return bool(_AFFIRMATION.search(normalize(text)))


def affirmation_file_request(text, history=None):
    """«تمام» right after an unfulfilled file promise -> send it now."""
    if not is_affirmation(text) or not pending_file_promise(history):
        return None
    content, _hint = last_content(history)
    return FileRequest(
        filename=infer_filename("", history, content),
        topic="" if content else "الملف اللي وعدت فيه قبل شوي",
        reason="affirmation after file promise",
    )
