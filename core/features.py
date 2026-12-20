"""BloomyAI 5.0 feature logic: check-ins, reminders, welcome, XP, fun,
utility, automod-lite, user facts, giveaways.

Pure/testable logic + a small SQLite store (same DB file as Memory).
Discord wiring lives in main.py.
"""
import json
import os
import random
import re
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone

try:
    from zoneinfo import ZoneInfo
    RIYADH = ZoneInfo("Asia/Riyadh")
except Exception:  # pragma: no cover
    RIYADH = timezone(timedelta(hours=3))

# ------------------------------------------------------------------ store

class FeatureStore:
    def __init__(self, path=None):
        from config import Config
        self.path = path or Config.DATABASE_PATH
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=30000")
        with self.lock:
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS reminders(
              id INTEGER PRIMARY KEY AUTOINCREMENT, guild_id INTEGER, channel_id INTEGER,
              user_id INTEGER, text TEXT, due_at REAL, done INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS xp(
              guild_id INTEGER, user_id INTEGER, xp INTEGER DEFAULT 0,
              level INTEGER DEFAULT 0, last_at REAL DEFAULT 0, messages INTEGER DEFAULT 0,
              PRIMARY KEY(guild_id,user_id));
            CREATE TABLE IF NOT EXISTS user_facts(
              guild_id INTEGER, user_id INTEGER, fact TEXT, created_at REAL,
              PRIMARY KEY(guild_id,user_id,fact));
            CREATE TABLE IF NOT EXISTS giveaways(
              id INTEGER PRIMARY KEY AUTOINCREMENT, guild_id INTEGER, channel_id INTEGER,
              message_id INTEGER, prize TEXT, ends_at REAL, entries TEXT DEFAULT '[]',
              done INTEGER DEFAULT 0, host_id INTEGER);
            CREATE TABLE IF NOT EXISTS quotes(
              id INTEGER PRIMARY KEY AUTOINCREMENT, guild_id INTEGER, author TEXT,
              content TEXT, saved_by INTEGER, created_at REAL);
            CREATE TABLE IF NOT EXISTS checkin_state(
              guild_id INTEGER PRIMARY KEY, last_at REAL DEFAULT 0,
              day TEXT DEFAULT '', count INTEGER DEFAULT 0, recent TEXT DEFAULT '[]',
              next_at REAL DEFAULT 0);
            """)
            self.db.commit()

    # reminders
    def add_reminder(self, guild_id, channel_id, user_id, text, due_at):
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO reminders(guild_id,channel_id,user_id,text,due_at) VALUES(?,?,?,?,?)",
                (guild_id, channel_id, user_id, text, due_at))
            self.db.commit(); return cur.lastrowid

    def due_reminders(self, now):
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM reminders WHERE done=0 AND due_at<=?", (now,)).fetchall()
            self.db.execute("UPDATE reminders SET done=1 WHERE done=0 AND due_at<=?", (now,))
            self.db.commit()
            return [dict(r) for r in rows]

    def pending_reminders(self, user_id):
        with self.lock:
            return [dict(r) for r in self.db.execute(
                "SELECT * FROM reminders WHERE done=0 AND user_id=? ORDER BY due_at", (user_id,))]

    # xp
    def award_xp(self, guild_id, user_id, amount, cooldown, now=None):
        now = now or time.time()
        with self.lock:
            row = self.db.execute("SELECT * FROM xp WHERE guild_id=? AND user_id=?",
                                  (guild_id, user_id)).fetchone()
            if row and now - row["last_at"] < cooldown:
                return None
            xp = (row["xp"] if row else 0) + amount
            msgs = (row["messages"] if row else 0) + 1
            old_level = row["level"] if row else 0
            level = level_for_xp(xp)
            self.db.execute(
                "INSERT INTO xp VALUES(?,?,?,?,?,?) ON CONFLICT(guild_id,user_id) "
                "DO UPDATE SET xp=excluded.xp,level=excluded.level,last_at=excluded.last_at,messages=excluded.messages",
                (guild_id, user_id, xp, level, now, msgs))
            self.db.commit()
            return {"xp": xp, "level": level, "leveled_up": level > old_level, "messages": msgs}

    def get_xp(self, guild_id, user_id):
        with self.lock:
            row = self.db.execute("SELECT * FROM xp WHERE guild_id=? AND user_id=?",
                                  (guild_id, user_id)).fetchone()
            return dict(row) if row else {"xp": 0, "level": 0, "messages": 0}

    def leaderboard(self, guild_id, limit=10):
        with self.lock:
            return [dict(r) for r in self.db.execute(
                "SELECT * FROM xp WHERE guild_id=? ORDER BY xp DESC LIMIT ?", (guild_id, limit))]

    def rank_of(self, guild_id, user_id):
        with self.lock:
            row = self.db.execute(
                "SELECT COUNT(*)+1 AS r FROM xp WHERE guild_id=? AND xp>(SELECT COALESCE((SELECT xp FROM xp WHERE guild_id=? AND user_id=?),0))",
                (guild_id, guild_id, user_id)).fetchone()
            return int(row["r"])

    # facts
    def add_fact(self, guild_id, user_id, fact):
        fact = fact.strip()[:200]
        if not fact:
            return False
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO user_facts VALUES(?,?,?,?)",
                            (guild_id, user_id, fact, time.time()))
            # keep newest 30
            self.db.execute(
                "DELETE FROM user_facts WHERE guild_id=? AND user_id=? AND fact NOT IN "
                "(SELECT fact FROM user_facts WHERE guild_id=? AND user_id=? ORDER BY created_at DESC LIMIT 30)",
                (guild_id, user_id, guild_id, user_id))
            self.db.commit(); return True

    def facts(self, guild_id, user_id):
        with self.lock:
            return [r["fact"] for r in self.db.execute(
                "SELECT fact FROM user_facts WHERE guild_id=? AND user_id=? ORDER BY created_at",
                (guild_id, user_id))]

    def clear_facts(self, guild_id, user_id):
        with self.lock:
            self.db.execute("DELETE FROM user_facts WHERE guild_id=? AND user_id=?", (guild_id, user_id))
            self.db.commit()

    # giveaways
    def add_giveaway(self, guild_id, channel_id, prize, ends_at, host_id):
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO giveaways(guild_id,channel_id,prize,ends_at,host_id) VALUES(?,?,?,?,?)",
                (guild_id, channel_id, prize, ends_at, host_id))
            self.db.commit(); return cur.lastrowid

    def set_giveaway_message(self, gid, message_id):
        with self.lock:
            self.db.execute("UPDATE giveaways SET message_id=? WHERE id=?", (message_id, gid))
            self.db.commit()

    def enter_giveaway(self, gid, user_id):
        with self.lock:
            row = self.db.execute("SELECT entries,done FROM giveaways WHERE id=?", (gid,)).fetchone()
            if not row or row["done"]:
                return None
            entries = json.loads(row["entries"] or "[]")
            if user_id in entries:
                return False
            entries.append(user_id)
            self.db.execute("UPDATE giveaways SET entries=? WHERE id=?", (json.dumps(entries), gid))
            self.db.commit(); return True

    def due_giveaways(self, now):
        with self.lock:
            rows = self.db.execute("SELECT * FROM giveaways WHERE done=0 AND ends_at<=?", (now,)).fetchall()
            self.db.execute("UPDATE giveaways SET done=1 WHERE done=0 AND ends_at<=?", (now,))
            self.db.commit()
            out = []
            for r in rows:
                d = dict(r); d["entries"] = json.loads(d["entries"] or "[]"); out.append(d)
            return out

    def active_giveaways(self):
        with self.lock:
            return [dict(r) for r in self.db.execute("SELECT * FROM giveaways WHERE done=0")]

    # quotes
    def add_quote(self, guild_id, author, content, saved_by):
        with self.lock:
            cur = self.db.execute("INSERT INTO quotes(guild_id,author,content,saved_by,created_at) VALUES(?,?,?,?,?)",
                                  (guild_id, author, content[:1000], saved_by, time.time()))
            self.db.commit(); return cur.lastrowid

    def quotes(self, guild_id, limit=10):
        with self.lock:
            return [dict(r) for r in self.db.execute(
                "SELECT * FROM quotes WHERE guild_id=? ORDER BY id DESC LIMIT ?", (guild_id, limit))]

    # checkin state
    def checkin_state(self, guild_id):
        with self.lock:
            row = self.db.execute("SELECT * FROM checkin_state WHERE guild_id=?", (guild_id,)).fetchone()
            if not row:
                return {"guild_id": guild_id, "last_at": 0, "day": "", "count": 0, "recent": [], "next_at": 0}
            d = dict(row); d["recent"] = json.loads(d["recent"] or "[]"); return d

    def save_checkin(self, guild_id, last_at, day, count, recent, next_at):
        with self.lock:
            self.db.execute(
                "INSERT INTO checkin_state VALUES(?,?,?,?,?,?) ON CONFLICT(guild_id) DO UPDATE SET "
                "last_at=excluded.last_at,day=excluded.day,count=excluded.count,recent=excluded.recent,next_at=excluded.next_at",
                (guild_id, last_at, day, count, json.dumps(recent[-10:]), next_at))
            self.db.commit()

# ------------------------------------------------------------------ XP math

def xp_for_level(level):
    return 100 * level * level

def level_for_xp(xp):
    level = 0
    while xp_for_level(level + 1) <= xp:
        level += 1
    return level

def xp_progress(xp):
    level = level_for_xp(xp)
    cur, nxt = xp_for_level(level), xp_for_level(level + 1)
    return level, xp - cur, nxt - cur

# ------------------------------------------------------------------ parsing

_AR_NUM = {"دقيقة": 60, "دقيقه": 60, "دقيقتين": 120, "خمس دقائق": 300, "عشر دقائق": 600,
           "ربع ساعة": 900, "نص ساعة": 1800, "نصف ساعة": 1800, "ساعة": 3600, "ساعه": 3600,
           "ساعتين": 7200, "يوم": 86400, "يومين": 172800, "اسبوع": 604800, "أسبوع": 604800}
_UNIT = {"ثانية": 1, "ثواني": 1, "دقيقة": 60, "دقائق": 60, "دقيقه": 60, "ساعة": 3600,
         "ساعات": 3600, "ساعه": 3600, "يوم": 86400, "ايام": 86400, "أيام": 86400,
         "s": 1, "m": 60, "min": 60, "h": 3600, "d": 86400, "w": 604800}

def parse_duration(text):
    """Seconds from '10m' / 'ساعة' / '5 دقائق' / 'يومين' or None."""
    t = str(text or "").strip().lower()
    for phrase, secs in sorted(_AR_NUM.items(), key=lambda kv: -len(kv[0])):
        if t == phrase or t.endswith(" " + phrase):
            m = re.match(r"(\d+)\s+", t)
            return secs * int(m.group(1)) if m and phrase in ("دقيقة", "ساعة", "يوم") else secs
    m = re.search(r"(\d+)\s*([a-z]+|ثانية|ثواني|دقيقة|دقائق|دقيقه|ساعة|ساعات|ساعه|يوم|ايام|أيام)\b", t)
    if m and m.group(2) in _UNIT:
        return int(m.group(1)) * _UNIT[m.group(2)]
    return None

def parse_reminder(text, now=None):
    """«ذكرني بعد ساعة اشرب موية» / «ذكرني بكرة الساعة 5 ...» -> (due_ts, what) or None."""
    now_dt = now or datetime.now(RIYADH)
    t = str(text or "").strip()
    m = re.match(r"(?:ذكرني|ذكّرني|remind me)\s+(.+)", t, re.I)
    if not m:
        return None
    rest = m.group(1).strip()
    # بكرة الساعة 5 [مساء/صباح] ...
    m2 = re.match(r"(بكرة|بكره|غداً|غدا|tomorrow)\s+(?:الساعة\s*)?(\d{1,2})(?::(\d{2}))?\s*(مساءً?|صباحاً?|pm|am)?\s*(.*)", rest, re.I)
    if m2:
        hour = int(m2.group(2)); minute = int(m2.group(3) or 0)
        ap = (m2.group(4) or "").lower()
        if ap.startswith("مساء") or ap == "pm":
            hour = hour % 12 + 12
        due = (now_dt + timedelta(days=1)).replace(hour=hour % 24, minute=minute, second=0, microsecond=0)
        return due.timestamp(), (m2.group(5) or "تذكير").strip()
    # بعد X ...
    m3 = re.match(r"(?:بعد|in)\s+(.+?)(?:\s+(?:ان|أن|to)\s+|\s+)(.*)$", rest, re.I)
    if rest.startswith(("بعد", "in ")):
        # try longest duration prefix
        body = re.sub(r"^(بعد|in)\s+", "", rest, flags=re.I)
        words = body.split()
        for n in range(min(4, len(words)), 0, -1):
            secs = parse_duration(" ".join(words[:n]))
            if secs:
                what = re.sub(r"^(ان|أن|to)\s+", "", " ".join(words[n:])).strip() or "تذكير"
                return now_dt.timestamp() + secs, what
    return None

# ------------------------------------------------------------------ check-ins

CHECKIN_MESSAGES = [
    "وينك يا وحش؟ 👀 وش تسوي الحين؟",
    "هلا والله، كيف يومك؟ ☀️",
    "اشتقت لك ترا 😄 وش الأخبار؟",
    "يا هلا بصاحب السيرفر 👑 كيفك اليوم؟",
    "وش خططك اليوم يا بطل؟ 🎯",
    "تذكير ودي: اشرب موية وخذ بريك 💧 كيفك؟",
    "كيف المشاريع معك؟ في شي جديد؟ 🚀",
    "أخبارك؟ عساك طيب 🌸",
    "وين الغيبة؟ السيرفر ناقصه وجودك 😎",
    "كيف النوم والأكل؟ اهتم بنفسك يا وحش 💪",
    "وش آخر شي ضحّكك؟ شاركني 😂",
    "يومك ماشي تمام ولا نرفع المعنويات؟ 🔥",
]

def pick_checkin(recent, rng=None):
    rng = rng or random
    pool = [m for m in CHECKIN_MESSAGES if m not in (recent or [])] or CHECKIN_MESSAGES
    return rng.choice(pool)

def in_quiet_hours(now_dt, start=1, end=8):
    h = now_dt.hour
    return start <= h < end if start < end else (h >= start or h < end)

def checkin_due(state, now_ts, now_dt, owner_last_active, enabled=True,
                quiet_start=1, quiet_end=8, cap=3, recent_window=1800):
    if not enabled:
        return False, "disabled"
    if in_quiet_hours(now_dt, quiet_start, quiet_end):
        return False, "quiet"
    day = now_dt.strftime("%Y-%m-%d")
    if state.get("day") == day and state.get("count", 0) >= cap:
        return False, "cap"
    if owner_last_active and now_ts - owner_last_active < recent_window:
        return False, "recent"
    if state.get("next_at") and now_ts < state["next_at"]:
        return False, "waiting"
    return True, "due"

def next_checkin_delay(min_hours=4, max_hours=10, rng=None):
    rng = rng or random
    return rng.uniform(min_hours, max_hours) * 3600

_CHECKIN_CTRL = [
    ("now", re.compile(r"(منشني|اسال عني|اسأل عني)\s+(الحين|الآن|الان|now)|check ?in now", re.I)),
    ("off", re.compile(r"(وقف|طفي|أوقف|اوقف)\s+(المنشنات|السؤال عني|التشيك)|لا\s+(تمنشني|تسأل عني|تسال عني)|checkin off", re.I)),
    ("on", re.compile(r"(منشني|اسال عني|اسأل عني)\s+(كل شوي|دايم|دائماً|always)|فعّل?\s+(المنشنات|السؤال عني)|checkin on", re.I)),
    ("status", re.compile(r"(حالة|وضع)\s+(المنشنات|السؤال عني)|checkin status", re.I)),
]

def detect_checkin_control(text):
    for kind, pat in _CHECKIN_CTRL:
        if pat.search(str(text or "")):
            return kind
    return None

# ------------------------------------------------------------------ fun

JOKES = [
    "ليش الكمبيوتر راح للدكتور؟ لأنه عنده فيروس 😂",
    "وش قال الجدار للجدار؟ نتقابل عند الزاوية 😂",
    "ليش السمكة ما تحب الكمبيوتر؟ تخاف من الشبكة 🐟",
    "وش أسرع شي بالدنيا؟ الفكرة، تجيك قبل ما تفكر فيها 😂",
    "ليش القمر ما ياكل؟ لأنه دايمًا شبعان نور 🌙",
    "وش قال الصفر للثمانية؟ حزامك حلو 😂",
    "ليش النحلة شعرها دايمًا مرتب؟ عندها مشط عسل 🍯",
    "وش الفرق بين البطة؟ 😂",
]
FACTS = [
    "الأخطبوط عنده ثلاث قلوب 🐙",
    "العسل ما يفسد أبدًا، لقوا عسل عمره آلاف السنين وصالح للأكل 🍯",
    "قلب الحوت الأزرق بحجم سيارة صغيرة 🐋",
    "الموز يعتبر توت، والفراولة لا 🍌",
    "فيه نجوم بالكون أكثر من حبات رمل شواطئ الأرض ✨",
    "الدماغ يولّد كهرباء تكفي تشغيل لمبة صغيرة 💡",
    "يوم على كوكب الزهرة أطول من سنته 🪐",
    "الباندا تقضي 12 ساعة بالأكل يوميًا 🐼",
]
EIGHTBALL = ["أكيد إي ✅", "غالبًا إي 👍", "ممكن، جرّب 🤔", "مو واضح الحين 🌫️",
             "غالبًا لا 👎", "لا، لا تسويها ❌", "النجوم تقول إي ✨", "اسألني بعدين 😄"]

def detect_fun(text):
    t = str(text or "").strip()
    low = t.lower()
    if re.search(r"(ارم|ارمي|اقلب)\s+(عملة|عمله)|coin ?flip|راس ولا كتابة|وجه ولا ظهر", low):
        return "coin"
    if re.search(r"(ارم|ارمي)\s+(نرد|زهر)|dice|roll", low):
        return "dice"
    if re.search(r"(كرة|كره)\s+(الحظ|السحر)|8 ?ball|magic ball", low):
        return "8ball"
    if re.search(r"(قول|عطني|ابي|ابغى|هات)\s+(لي\s+)?(نكتة|نكته)|نكتة اليوم|joke", low):
        return "joke"
    if re.search(r"(قول|عطني|ابي|ابغى|هات)\s+(لي\s+)?(معلومة|معلومه|حقيقة|حقيقه)|معلومة اليوم|fact", low):
        return "fact"
    return None

def fun_result(kind, rng=None):
    rng = rng or random
    if kind == "coin":
        return "🪙 " + rng.choice(["وجه (راس)", "ظهر (كتابة)"])
    if kind == "dice":
        return f"🎲 طلع لك: **{rng.randint(1, 6)}**"
    if kind == "8ball":
        return "🎱 " + rng.choice(EIGHTBALL)
    if kind == "joke":
        return rng.choice(JOKES)
    if kind == "fact":
        return "💡 " + rng.choice(FACTS)
    return ""

# ------------------------------------------------------------------ automod

_INVITE = re.compile(r"(discord\.gg|discord\.com/invite|discordapp\.com/invite)/\S+", re.I)

def automod_check(text, recent_texts=None):
    """Returns reason string or None. recent_texts: author's last messages."""
    t = str(text or "")
    if _INVITE.search(t):
        return "invite"
    letters = [c for c in t if c.isalpha() and c.isascii()]
    if len(letters) >= 20 and sum(c.isupper() for c in letters) / len(letters) > 0.8:
        return "caps"
    norm = re.sub(r"\s+", " ", t.strip().lower())
    if norm and recent_texts and sum(1 for r in recent_texts if re.sub(r"\s+", " ", str(r).strip().lower()) == norm) >= 2:
        return "spam"
    if len(re.findall(r"https?://", t)) >= 4:
        return "links"
    return None

# ------------------------------------------------------------------ facts

_FACT_PATTERNS = [
    (re.compile(r"(?:اسمي|انا اسمي|أنا اسمي)\s+([^\s,.،!؟]{2,30})"), "اسمه {0}"),
    (re.compile(r"(?:احب|أحب|اعشق|أعشق)\s+(.{2,60}?)(?:[.!؟]|$)"), "يحب {0}"),
    (re.compile(r"(?:اكره|أكره|ما احب|ما أحب)\s+(.{2,60}?)(?:[.!؟]|$)"), "يكره {0}"),
    (re.compile(r"(?:عمري)\s+(\d{1,3})"), "عمره {0}"),
    (re.compile(r"(?:اسكن|أسكن|ساكن)\s+(?:في\s+)?(.{2,40}?)(?:[.!؟]|$)"), "يسكن في {0}"),
    (re.compile(r"(?:my name is)\s+([A-Za-z]{2,30})", re.I), "اسمه {0}"),
    (re.compile(r"(?:i love|i like)\s+(.{2,60}?)(?:[.!?]|$)", re.I), "يحب {0}"),
    (re.compile(r"(?:i hate)\s+(.{2,60}?)(?:[.!?]|$)", re.I), "يكره {0}"),
]

def extract_facts(text):
    t = str(text or "").strip()
    if len(t) > 300 or "؟" in t or "?" in t:
        return []
    out = []
    for pat, fmt in _FACT_PATTERNS:
        m = pat.search(t)
        if m:
            val = m.group(1).strip(" .،")
            # avoid capturing questions/negations as likes
            if val and not re.search(r"(وش|ايش|ليه|كيف|متى)", val):
                out.append(fmt.format(val))
    return out

def facts_prompt_block(facts):
    if not facts:
        return ""
    return ("KNOWN FACTS ABOUT THIS USER (use naturally, don't recite):\n"
            + "\n".join("- " + f for f in facts[:15]))

# ------------------------------------------------------------------ language

def detect_language(text):
    t = str(text or "")
    if re.search(r"[\u0600-\u06FF]", t):
        return "ar"
    low = " " + t.lower() + " "
    scores = {
        "es": sum(w in low for w in (" hola ", " gracias ", " que ", " como ", " amigo ", " por favor ", " buenos ")),
        "fr": sum(w in low for w in (" bonjour ", " merci ", " comment ", " salut ", " ami ", " s'il ")),
        "en": sum(w in low for w in (" the ", " hello ", " thanks ", " how ", " what ", " you ", " please ")),
        "de": sum(w in low for w in (" hallo ", " danke ", " wie ", " und ", " bitte ")),
        "pt": sum(w in low for w in (" ola ", " obrigado ", " como ", " voce ")),
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "en"

CASUAL_REGISTER = {
    "ar": "Saudi Arabic dialect (عامي سعودي)",
    "en": "casual English slang",
    "es": "informal Spanish (español coloquial)",
    "fr": "familier French (français familier)",
    "de": "casual German (Umgangssprache)",
    "pt": "informal Portuguese (português coloquial)",
}

# ------------------------------------------------------------------ permissions

# Discord permission bits (subset that matters for Bloomy).
PERMISSION_BITS = {
    "create_instant_invite": 1 << 0, "kick_members": 1 << 1, "ban_members": 1 << 2,
    "administrator": 1 << 3, "manage_channels": 1 << 4, "manage_guild": 1 << 5,
    "add_reactions": 1 << 6, "view_audit_log": 1 << 7, "view_channel": 1 << 10,
    "send_messages": 1 << 11, "manage_messages": 1 << 13, "embed_links": 1 << 14,
    "attach_files": 1 << 15, "read_message_history": 1 << 16, "mention_everyone": 1 << 17,
    "connect": 1 << 20, "speak": 1 << 21, "manage_nicknames": 1 << 27,
    "manage_roles": 1 << 28, "manage_webhooks": 1 << 29,
}
RECOMMENDED_PERMISSIONS = ["view_channel", "send_messages", "manage_messages",
                           "manage_channels", "manage_roles", "manage_nicknames",
                           "manage_guild", "add_reactions", "embed_links",
                           "attach_files", "read_message_history"]

def permission_audit(granted):
    """granted: iterable of permission names the bot has. Returns dict."""
    granted = set(granted or [])
    if "administrator" in granted:
        return {"administrator": True, "have": sorted(granted), "missing": []}
    missing = [p for p in RECOMMENDED_PERMISSIONS if p not in granted]
    return {"administrator": False, "have": sorted(granted), "missing": missing}

def invite_url(client_id, administrator=True):
    perms = 8 if administrator else sum(PERMISSION_BITS[p] for p in RECOMMENDED_PERMISSIONS)
    return (f"https://discord.com/oauth2/authorize?client_id={client_id}"
            f"&permissions={perms}&scope=bot%20applications.commands")

_NICK_PATTERNS = [
    ("self", re.compile(r"(?:غير|غيّر|بدل)\s+(?:نكنيمي|اسمي بالسيرفر|لقبي)\s+(?:الى|إلى|ل)?\s*(.+)", re.I)),
    ("bot", re.compile(r"(?:غير|غيّر|بدل)\s+(?:اسمك|نكنيمك)\s+(?:الى|إلى|ل)?\s*(.+)", re.I)),
]

def detect_nickname_request(text):
    t = str(text or "").strip()
    for kind, pat in _NICK_PATTERNS:
        m = pat.search(t)
        if m:
            name = m.group(1).strip(" .،!")[:32]
            if name:
                return kind, name
    return None

def pick_winner(entries, rng=None):
    if not entries:
        return None
    return (rng or random).choice(list(entries))
