"""BloomyAI 5.1 voice music: join voice, play requested/random songs.

Natural language («ادخل الفويس», «شغل اغنية عشوائية», «ادخل فويس لحالك
وشغل اغنية») + slash commands. Streaming via yt-dlp (search/URL resolve)
+ FFmpegPCMAudio; needs PyNaCl for voice encryption and an ffmpeg binary
on the host. Everything degrades with a clear Arabic message when those
are missing (e.g. some free hosts) instead of crashing the bot.
"""
import asyncio
import logging
import random
import subprocess
import time
import re
import shutil
from collections import deque
from dataclasses import dataclass, field

import discord

from core.intent import normalize
from core import ui as bui

logger = logging.getLogger("BloomyAI.music")

try:
    import yt_dlp
except Exception:  # pragma: no cover - depends on host install
    yt_dlp = None

try:
    import nacl  # noqa: F401  (PyNaCl, required by discord.py voice)
    _NACL_OK = True
except Exception:  # pragma: no cover
    _NACL_OK = False

try:
    import davey  # noqa: F401  (DAVE voice encryption, discord.py >= 2.6)
    _DAVEY_OK = True
except Exception:  # pragma: no cover
    _DAVEY_OK = False


_FFMPEG_PROBE_CACHE = {}


def resolved_ffmpeg_path(ffmpeg_path="ffmpeg"):
    """5.4: find a runnable ffmpeg anywhere sane: configured path,
    PATH, imageio-ffmpeg's bundled binary (pip-installable, the fix
    when the host ships none), or ./bin/ffmpeg inside the bot folder."""
    import os
    candidates = []
    if ffmpeg_path and os.path.sep in str(ffmpeg_path):
        candidates.append(str(ffmpeg_path))
    # 5.6: prefer imageio-ffmpeg's bundled binary over the host's
    # /usr/bin/ffmpeg, whose -version hung 5s live on Wispbyte and
    # got a present ffmpeg judged missing.
    try:
        import imageio_ffmpeg
        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    found = shutil.which(ffmpeg_path or "ffmpeg")
    if found:
        candidates.append(found)
    candidates.append(os.path.join(os.getcwd(), "bin", "ffmpeg"))
    candidates.append(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "bin", "ffmpeg"))
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return ""


def ffmpeg_probe(ffmpeg_path="ffmpeg"):
    """(found, version_line) — checked at startup, logged, cached."""
    if ffmpeg_path in _FFMPEG_PROBE_CACHE:
        return _FFMPEG_PROBE_CACHE[ffmpeg_path]
    exe = resolved_ffmpeg_path(ffmpeg_path)
    if not exe:
        result = (False, "")
    else:
        # 5.6: an existing executable IS found. -version is only for
        # the log line; a slow/hung probe (5s timeout live) must not
        # flip a present ffmpeg to missing. Short timeout, child is
        # killed by subprocess.run on expiry, startup never stalls.
        try:
            out = subprocess.run(
                [exe, "-version"], capture_output=True, text=True,
                timeout=2)
            line = (out.stdout or out.stderr or "").splitlines()
            result = (True, line[0].strip() if line else exe)
        except Exception as exc:
            logger.warning(
                "ffmpeg probe slow/failed but binary present, using it "
                "| path=%s error=%s", exe, exc)
            result = (True, exe)
    _FFMPEG_PROBE_CACHE[ffmpeg_path] = result
    return result


def opus_loaded():
    try:
        if discord.opus.is_loaded():
            return True
        import ctypes.util
        lib = ctypes.util.find_library("opus")
        if lib:
            discord.opus.load_opus(lib)
        return bool(discord.opus.is_loaded())
    except Exception:
        return False


def voice_available(ffmpeg_path="ffmpeg"):
    """(ok, [Arabic reasons]) — checked at startup and before joining."""
    reasons = []
    if yt_dlp is None:
        reasons.append("مكتبة yt-dlp مو مثبّتة (ارفع requirements.txt 5.6 وأعد التشغيل)")
    if not _NACL_OK:
        reasons.append("مكتبة PyNaCl مو مثبّتة (ارفع requirements.txt 5.6 وأعد التشغيل)")
    if not _DAVEY_OK:
        reasons.append("مكتبة davey مو مثبّتة (ارفع requirements.txt 5.6 وأعد التشغيل)")
    if not ffmpeg_probe(ffmpeg_path)[0]:
        reasons.append(
            "برنامج ffmpeg مو موجود (ارفع requirements.txt نسخة 5.6 "
            "وأعد التشغيل، يثبّت imageio-ffmpeg تلقائيًا)")
    return (not reasons), reasons


# ------------------------------------------------------------------ tracks
@dataclass
class Track:
    title: str
    stream_url: str = ""
    webpage_url: str = ""
    duration: int = 0
    thumbnail: str = ""
    requester: str = ""
    query: str = ""
    acodec: str = ""
    ext: str = ""

    def duration_text(self):
        if not self.duration:
            return "—"
        m, s = divmod(int(self.duration), 60)
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


RANDOM_POOL = [
    # Arabic vibes
    "اغنية عربية هادية", "طرب عربي اصيل", "اغاني سعودية مشهورة",
    "فيروز اغاني", "ام كلثوم طرب", "عبدالمجيد عبدالله اغاني",
    "محمد عبده اغاني", "راشد الماجد اغاني", "عمرو دياب اغاني",
    "اغاني خليجية حماسية", "شيلات حماسية", "اغنية عربية رومانسية",
    "نانسي عجرم اغاني", "تامر حسني اغاني", "اصالة اغاني",
    # English / global
    "lofi hip hop beats", "chill pop songs", "top hits 2024 pop",
    "acoustic covers relaxing", "jazz cafe music", "piano relaxing music",
    "edm party mix", "rock classics playlist", "indie pop songs",
    "synthwave mix", "anime opening songs", "video game music chill",
    "happy upbeat songs", "night drive music",
]


class RandomPicker:
    """Random pool picks with no immediate repeats (remembers recent)."""

    def __init__(self, pool=None, rng=None, memory=5):
        self.pool = list(pool or RANDOM_POOL)
        self.rng = rng or random.Random()
        self.memory = max(1, min(memory, len(self.pool) - 1))
        self.recent = deque(maxlen=self.memory)

    def pick(self):
        choices = [q for q in self.pool if q not in self.recent] or self.pool
        choice = self.rng.choice(choices)
        self.recent.append(choice)
        return choice


# ------------------------------------------------------- natural detection
@dataclass
class VoiceRequest:
    action: str = ""      # join|join_random|play|play_random|leave|skip|
    #                       stop|pause|resume|queue|nowplaying|volume|diag
    query: str = ""
    alone: bool = False
    volume: int = -1


_NEGATIVE = re.compile(
    r"(وش|ايش|ما|ماذا)\s+(معنى|يعني)|معنى\s+كلمه|كيف\s+(اشغل|ادخل|اسوي)"
    r"|لا\s+(تدخل|تشغل|تغني)|ما\s+ابغى\s+(اغنيه|موسيقى|فويس)"
    r"|اكتب\s+كود|what does|how do i|don't (join|play)"
)
_RANDOM_WORD = re.compile(r"عشوائي|عشوايي|اي\s+(اغنيه|شي|شئ)|random|anything")
_SONG_WORD = re.compile(r"اغنيه|اغاني|موسيقى|طرب|شيله|song|music|track")
_ALONE_WORD = re.compile(r"لحالك|لوحدك|بنفسك|alone|by yourself")
_VOICE_WORD = re.compile(r"فويس|الصوتي|voice|vc\b")
_JOIN_WORD = re.compile(r"ادخل|خش|تعال|انضم|join|come")
_PLAY_WORD = re.compile(r"شغل|شغلي|حط|play|put on")
_LEAVE_WORD = re.compile(r"اطلع|اخرج|غادر|leave|disconnect|اطرد نفسك")
_SKIP_WORD = re.compile(r"تخطى|التالي|اللي بعدها|skip|next song|غير الاغنيه|بدل الاغنيه")
_STOP_WORD = re.compile(r"وقف الاغنيه|وقف الموسيقى|اسكت|stop( the)? (song|music)")
_PAUSE_WORD = re.compile(r"ايقاف مؤقت|وقفها شوي|pause")
_RESUME_WORD = re.compile(r"كمل الاغنيه|كملها|resume|شغلها ثاني")
_QUEUE_WORD = re.compile(r"وش القائمه|القائمه|الطابور|queue|وش الجاي")
_NOW_WORD = re.compile(r"وش الاغنيه ذي|وش يشتغل|وش مشغل|now playing|what'?s playing")
_VOLUME_WORD = re.compile(r"(الصوت|الفوليوم|volume)\s*(?:الى|ل|عند)?\s*(\d{1,3})")


_DIAG_WORD = re.compile(
    r"ماسمعت|ما اسمع|مافي صوت|ما فيه صوت|بدون صوت|الصوت ما|"
    r"الموسيقى ما|ما اشتغلت|ماشتغل|تتكلم بالمايك|علامه انه يتكلم|"
    r"تشخيص الصوت|حاله الصوت|وش حاله الفويس|voice diag|no sound|"
    r"can'?t hear|not hearing"
)


def detect_voice_request(text):
    """Voice/music intent from natural Arabic/English, or None for chat."""
    t = normalize(text)
    if not t:
        return None
    # «انت تتكلم بالمايك بس ماسمعتها وماسمعتك» — silent-voice report.
    # Checked before negatives so «ما» phrasing still routes to diag.
    if _DIAG_WORD.search(t) and (
            _VOICE_WORD.search(t) or _SONG_WORD.search(t)
            or "مايك" in t or "صوت" in t or "diag" in t
            or "hear" in t or "sound" in t):
        return VoiceRequest("diag")
    if _NEGATIVE.search(t):
        return None
    # Never hijack reactions / server-admin phrasing («حط رياكشن», «حط سلو مود»).
    if "رياكشن" in t or "reaction" in t:
        return None
    if re.search(r"سلو ?مود|كاتقوري|رولات?\b|صلاحيات", t) and not _SONG_WORD.search(t):
        return None
    alone = bool(_ALONE_WORD.search(t))
    m = _VOLUME_WORD.search(t)
    if m:
        return VoiceRequest("volume", volume=max(0, min(100, int(m.group(2)))))
    if _NOW_WORD.search(t):
        return VoiceRequest("nowplaying")
    if _QUEUE_WORD.search(t) and (_SONG_WORD.search(t) or "قائمه" in t
                                   or "queue" in t or "طابور" in t):
        return VoiceRequest("queue")
    if _SKIP_WORD.search(t):
        return VoiceRequest("skip")
    if _PAUSE_WORD.search(t):
        return VoiceRequest("pause")
    if _RESUME_WORD.search(t):
        return VoiceRequest("resume")
    if _STOP_WORD.search(t):
        return VoiceRequest("stop")
    if _LEAVE_WORD.search(t) and (_VOICE_WORD.search(t) or "اطلع" in t
                                   or "leave" in t or "disconnect" in t):
        return VoiceRequest("leave")

    wants_random = bool(_RANDOM_WORD.search(t))
    wants_song = bool(_SONG_WORD.search(t))
    # «حط» alone is too generic («حط رياكشن/سلو مود»); it only counts as
    # play with a song/voice/random word around it.
    wants_play = bool(re.search(r"شغل|شغلي|play|put on", t)) or (
        bool(_PLAY_WORD.search(t))
        and bool(_SONG_WORD.search(t) or _VOICE_WORD.search(t)
                 or _RANDOM_WORD.search(t)))
    wants_join = bool(_JOIN_WORD.search(t)) and bool(_VOICE_WORD.search(t))

    if wants_join and (wants_random or wants_song or wants_play):
        return VoiceRequest("join_random" if wants_random else "play",
                            query="" if wants_random else _extract_query(t),
                            alone=alone)
    if wants_join:
        return VoiceRequest("join", alone=alone)
    if wants_play and wants_random:
        return VoiceRequest("play_random", alone=alone)
    if wants_play and (wants_song or _extract_query(t)):
        query = _extract_query(t)
        if query or wants_song:
            return VoiceRequest("play", query=query, alone=alone)
    if wants_random and wants_song:
        return VoiceRequest("play_random", alone=alone)
    return None


def _extract_query(t):
    """Song query after the play verb, minus filler words."""
    m = re.search(r"(?:شغل|شغلي|حط|play|put on)\s+(?:لي\s+|لنا\s+)?(.+)$", t)
    if not m:
        return ""
    q = m.group(1).strip(" .،,!؟?")
    q = re.sub(r"^(اغنيه|اغاني|موسيقى|song|music)\s+", "", q)
    q = re.sub(r"\s+(بالفويس|في الفويس|عشوائيه?|random)$", "", q)
    if q in ("", "اغنيه", "موسيقى", "شي", "اي شي"):
        return ""
    return q


# ---------------------------------------------------------------- resolver
YTDL_OPTS = {
    # 5.5 CPU guard: low-bitrate opus first so ffmpeg can pass it
    # through with codec=copy (almost no encode CPU on free hosts);
    # m4a/AAC second, everything capped at 128k.
    "format": ("bestaudio[acodec=opus][abr<=96]/bestaudio[ext=m4a][abr<=128]"
               "/bestaudio[abr<=128]/bestaudio/best"),
    "quiet": True,
    "no_warnings": False,
    "noplaylist": True,
    "default_search": "ytsearch1",
    "source_address": "0.0.0.0",
    "extract_flat": False,
    "retries": 1,  # 5.5 CPU guard (was 3+3 per attempt)
    "fragment_retries": 1,
    "socket_timeout": 10,
    "http_headers": {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) "
                                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                                   "Chrome/120.0 Safari/537.36"},
}
ALT_FORMAT = "bestaudio[ext=m4a][abr<=128]/bestaudio[abr<=128]/bestaudio/best"
# 5.5 CPU guard constants (asserted by tests/test_v55.py)
MAX_RESOLVE_ATTEMPTS = 3
RESOLVE_ATTEMPT_DELAY_SECONDS = 2.0
FFMPEG_BEFORE_OPTIONS = ("-reconnect 1 -reconnect_streamed 1 "
                         "-reconnect_delay_max 5 -nostdin -threads 1")
OPUS_BITRATE_KBPS = 64


def _extract_sync(query, ydl_factory=None, format_override=""):
    factory = ydl_factory or (lambda opts: yt_dlp.YoutubeDL(opts))
    opts = dict(YTDL_OPTS)
    if format_override:
        opts["format"] = format_override
    with factory(opts) as ydl:
        info = ydl.extract_info(query, download=False)
    if info and info.get("entries"):
        entries = [e for e in info["entries"] if e]
        info = entries[0] if entries else None
    return info


def classify_extract_error(error_text):
    """Plain-Arabic likely cause from a yt-dlp/ffmpeg error string."""
    t = str(error_text or "").lower()
    if "sign in to confirm" in t or "not a bot" in t or "bot" in t \
            and "confirm" in t:
        return ("يوتيوب حجب IP الاستضافة وطلب إثبات إنك مو بوت "
                "(bot check) — ذا أشهر سبب على الاستضافات المجانية")
    if "403" in t or "forbidden" in t:
        return "المصدر رفض الطلب (403) — غالبًا حجب على IP الاستضافة"
    if "ffmpeg" in t and ("not found" in t or "no such" in t):
        return "ffmpeg مو موجود على الاستضافة"
    if "unavailable" in t or "private" in t or "removed" in t:
        return "الفيديو غير متاح/خاص/محذوف"
    if "timed out" in t or "timeout" in t or "connection" in t:
        return "انقطع الاتصال بالمصدر (مهلة/شبكة الاستضافة)"
    if "opus" in t or "nacl" in t or "dave" in t:
        return "مكتبة تشفير الصوت (opus/PyNaCl/davey) ناقصة أو فشلت"
    return "سبب غير مؤكد — آخر خطأ باللوق يوضحه"


# Last resolve failure, surfaced by diagnostics so Hamoud's screenshot
# of «تشخيص الصوت» names the real cause instead of silence.
LAST_RESOLVE_ERROR = {"query": "", "error": "", "cause": ""}


async def resolve_track(query, requester="", ydl_factory=None,
                        format_override=""):
    """Search text or URL -> Track with a direct stream URL (or None).

    5.4 attempts, each logged: primary format -> alternate format ->
    SoundCloud search (legal alternate source when YouTube blocks the
    host IP). Every failure is classified into LAST_RESOLVE_ERROR."""
    if yt_dlp is None and ydl_factory is None:
        logger.error("resolve_track: yt-dlp is not installed")
        LAST_RESOLVE_ERROR.update(
            query=query, error="yt-dlp not installed",
            cause="مكتبة yt-dlp مو مثبّتة على الاستضافة")
        return None
    is_url = bool(re.match(r"https?://", query or ""))
    attempts = []
    if is_url:
        attempts.append((query, format_override))
        if not format_override:
            attempts.append((query, ALT_FORMAT))
    else:
        attempts.append((f"ytsearch1:{query}", format_override))
        if not format_override:
            attempts.append((f"ytsearch1:{query}", ALT_FORMAT))
        attempts.append((f"scsearch1:{query}", ""))
    info = None
    last_exc = None
    attempts = attempts[:MAX_RESOLVE_ATTEMPTS]
    for i, (target, fmt) in enumerate(attempts, 1):
        if i > 1:
            # 5.5: never hammer sources back-to-back on failure.
            await asyncio.sleep(RESOLVE_ATTEMPT_DELAY_SECONDS)
        logger.info("resolve attempt %d/%d | target=%r format=%r",
                    i, len(attempts), target[:80], fmt or "primary")
        try:
            info = await asyncio.to_thread(
                _extract_sync, target, ydl_factory, fmt)
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "resolve attempt %d failed | target=%r error=%s",
                i, target[:80], str(exc)[:300])
            info = None
            continue
        if info and info.get("url"):
            if i > 1:
                logger.info("resolve succeeded on attempt %d | %r",
                            i, info.get("title"))
            break
        logger.warning("resolve attempt %d: no stream url | %r",
                       i, target[:80])
        info = None
    if not info or not info.get("url"):
        err = str(last_exc) if last_exc else "no stream url returned"
        LAST_RESOLVE_ERROR.update(
            query=query, error=err[:300],
            cause=classify_extract_error(err))
        logger.error("resolve_track FAILED all attempts | query=%r "
                     "cause=%s error=%s", query,
                     LAST_RESOLVE_ERROR["cause"], err[:300])
        return None
    logger.info(
        "Track resolved | title=%r ext=%s acodec=%s abr=%s duration=%s",
        info.get("title"), info.get("ext"), info.get("acodec"),
        info.get("abr"), info.get("duration"))
    return Track(
        title=info.get("title") or query,
        stream_url=info["url"],
        webpage_url=info.get("webpage_url") or "",
        duration=int(info.get("duration") or 0),
        thumbnail=info.get("thumbnail") or "",
        requester=requester,
        query=query,
        acodec=str(info.get("acodec") or ""),
        ext=str(info.get("ext") or ""),
    )


# ------------------------------------------------------------------ player
@dataclass
class GuildPlayer:
    guild_id: int
    queue: deque = field(default_factory=deque)
    current: Track = None
    volume: float = 0.5
    text_channel: object = None
    idle_task: object = None
    picker: RandomPicker = field(default_factory=RandomPicker)
    last_random_query: str = ""
    started_at: float = 0.0
    intentional_stop: bool = False
    retried_query: str = ""
    last_error: str = ""
    stage_log: deque = field(default_factory=lambda: deque(maxlen=12))

    def log_stage(self, text):
        stamp = time.strftime("%H:%M:%S")
        self.stage_log.append(f"{stamp} {text}")
        logger.info("voice stage | guild=%s %s", self.guild_id, text)

    def enqueue(self, track, max_queue=50):
        if len(self.queue) >= max_queue:
            return False
        self.queue.append(track)
        return True


class MusicManager:
    """Per-guild queues + playback. Source factory injectable for tests."""

    def __init__(self, bot, idle_seconds=60, default_volume=0.5,
                 max_queue=20, ffmpeg_path="ffmpeg", source_factory=None,
                 resolver=None):
        self.bot = bot
        self.idle_seconds = idle_seconds
        self.default_volume = default_volume
        self.max_queue = max_queue
        self.ffmpeg_path = ffmpeg_path
        self.source_factory = source_factory or self._ffmpeg_source
        self.resolver = resolver or resolve_track
        self.players = {}

    def player(self, guild_id):
        if guild_id not in self.players:
            self.players[guild_id] = GuildPlayer(
                guild_id, volume=self.default_volume)
        return self.players[guild_id]

    def _ffmpeg_source(self, track, volume):
        """5.5 CPU guard: opus passthrough when the stream already is
        opus (codec=copy, ~zero encode CPU); otherwise one light
        64k opus encode in ffmpeg (threads=1). The old path decoded
        to PCM, scaled every frame in Python (PCMVolumeTransformer)
        and re-encoded opus in discord.py's voice thread — the
        heaviest possible route on a free host. Volume is baked in
        via -af for the encode path; passthrough keeps source level."""
        exe = resolved_ffmpeg_path(self.ffmpeg_path) or self.ffmpeg_path
        is_opus = "opus" in (getattr(track, "acodec", "") or "").lower()
        logger.info("ffmpeg source | exe=%s title=%r acodec=%s passthrough=%s",
                    exe, track.title, getattr(track, "acodec", ""), is_opus)
        if is_opus:
            return discord.FFmpegOpusAudio(
                track.stream_url, executable=exe, codec="copy",
                before_options=FFMPEG_BEFORE_OPTIONS,
                options="-vn -threads 1")
        vol = max(0.05, min(1.0, volume or 0.5))
        return discord.FFmpegOpusAudio(
            track.stream_url, executable=exe, codec="libopus",
            bitrate=OPUS_BITRATE_KBPS,
            before_options=FFMPEG_BEFORE_OPTIONS,
            options=f"-vn -threads 1 -ar 48000 -ac 2 -af volume={vol:.2f}")

    # ------------------------------------------------------------ joining
    async def join(self, guild, channel):
        vc = guild.voice_client
        if vc and vc.is_connected():
            if vc.channel.id != channel.id:
                await vc.move_to(channel)
            return vc
        if vc is not None:
            # Stale/dead voice client left after a disconnect — the
            # 5.3 «طلع من الفويس وبعدها كرش» state. Force-clean it.
            logger.warning("join: stale voice_client, force cleanup")
            try:
                await vc.disconnect(force=True)
            except Exception:
                logger.exception("stale voice disconnect failed")
            self.handle_disconnect(guild.id)
        vc = await channel.connect(timeout=20, reconnect=True)
        self.player(guild.id).log_stage(f"اتصل بقناة {channel.name}")
        return vc

    def handle_disconnect(self, guild_id):
        """Bot left/was kicked from voice: drop ALL playback state so
        the next message/command starts clean instead of touching a
        dead voice_client, stale current track or pending idle task."""
        player = self.players.get(guild_id)
        if player is None:
            return
        self._cancel_idle(player)
        player.current = None
        player.queue.clear()
        player.intentional_stop = True
        player.started_at = 0.0
        player.log_stage("انقطع الفويس — نظّفت حالة التشغيل")

    @staticmethod
    def pick_alone_channel(guild):
        """Most populated voice channel the bot can join, else the first."""
        candidates = []
        for ch in guild.voice_channels:
            perms = ch.permissions_for(guild.me) if guild.me else None
            if perms and not (perms.connect and perms.speak):
                continue
            humans = [m for m in ch.members if not m.bot]
            candidates.append((len(humans), ch))
        if not candidates:
            return None
        candidates.sort(key=lambda x: -x[0])
        return candidates[0][1]

    # ----------------------------------------------------------- playback
    async def play_query(self, guild, channel, text_channel, query,
                         requester=""):
        """Resolve + enqueue/start. Returns (status, track|message)."""
        player = self.player(guild.id)
        player.text_channel = text_channel
        track = await self.resolver(query, requester=requester)
        if track is None:
            return "not_found", None
        vc = await self.join(guild, channel)
        if player.current is not None or vc.is_playing() or vc.is_paused():
            if not player.enqueue(track, self.max_queue):
                return "queue_full", track
            return "queued", track
        await self._start(guild, vc, track)
        return "playing", track

    async def play_random(self, guild, channel, text_channel, requester=""):
        player = self.player(guild.id)
        query = player.picker.pick()
        player.last_random_query = query
        return await self.play_query(guild, channel, text_channel, query,
                                     requester=requester)

    async def _start(self, guild, vc, track):
        player = self.player(guild.id)
        self._cancel_idle(player)
        player.current = track
        player.started_at = time.monotonic()
        player.intentional_stop = False
        volume = player.volume if player.volume > 0 else 0.5
        if volume != player.volume:
            logger.warning("Volume was 0; restored to 50%% for playback")
            player.volume = volume
        logger.info(
            "Voice play start | guild=%s title=%r volume=%.2f ffmpeg=%s",
            guild.id, track.title, volume,
            ffmpeg_probe(self.ffmpeg_path)[0])
        try:
            source = self.source_factory(track, volume)
        except Exception as exc:
            logger.exception("Audio source creation failed | title=%r",
                             track.title)
            player.last_error = f"source: {exc}"
            await self._notify(
                player,
                "⚠️ ما قدرت أجهّز مصدر الصوت للأغنية ذي، "
                "سجّلت الخطأ باللوق. جرّب أغنية ثانية.")
            player.current = None
            self._schedule_idle(guild)
            return

        def _after(error):
            elapsed = time.monotonic() - player.started_at
            if error is not None:
                logger.error(
                    "Voice playback error | guild=%s title=%r "
                    "elapsed=%.1fs error=%r",
                    guild.id, track.title, elapsed, error)
                player.last_error = str(error)
            else:
                logger.info(
                    "Voice track ended | guild=%s title=%r elapsed=%.1fs "
                    "duration=%ss intentional=%s",
                    guild.id, track.title, elapsed, track.duration,
                    player.intentional_stop)
            # discord.py calls this from the audio thread; but if it ever
            # fires on the event-loop thread, schedule instead of blocking.
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is self.bot.loop:
                running.create_task(
                    self._advance(guild, error, elapsed, track))
                return
            fut = asyncio.run_coroutine_threadsafe(
                self._advance(guild, error, elapsed, track), self.bot.loop)
            try:
                fut.result(timeout=30)
            except Exception:
                logger.exception("Voice advance scheduling failed")

        player.log_stage(f"بدء تشغيل: {track.title[:60]}")
        try:
            vc.play(source, after=_after)
        except Exception as exc:
            # Already playing / disconnected mid-start: never crash.
            logger.exception("vc.play failed | title=%r", track.title)
            player.last_error = f"play: {exc}"
            player.current = None
            await self._notify(
                player,
                "⚠️ ما قدرت أبدأ التشغيل (الاتصال تغيّر فجأة)، "
                "سجّلت الخطأ. جرّب مرة ثانية.")
            self._schedule_idle(guild)
            return
        if player.text_channel is not None:
            try:
                await player.text_channel.send(
                    embed=now_playing_embed(track, player),
                    view=MusicControls(self, guild.id))
            except Exception:
                pass

    async def _notify(self, player, text):
        if player.text_channel is not None:
            try:
                await player.text_channel.send(text)
            except Exception:
                logger.exception("Voice notify send failed")

    async def _advance(self, guild, error=None, elapsed=0.0, track=None):
        """Autoplay next queued track, else start the idle disconnect.

        A track that ends within seconds (or errors) while its real
        duration is long means the stream produced no audible audio —
        the 2026-12-21 «يتكلم بالمايك بس ما نسمع» failure. Retry once
        with a fresh resolve + alternate format, then say so honestly
        instead of silently looping/claiming playback.
        """
        player = self.player(guild.id)
        vc = guild.voice_client
        failed_early = bool(
            track is not None and not player.intentional_stop
            and (error is not None
                 or (elapsed < 8 and (track.duration or 0) > 20)))
        player.current = None
        if vc is None or not vc.is_connected():
            player.queue.clear()
            return
        if failed_early and track.query \
                and player.retried_query != track.query:
            player.retried_query = track.query
            logger.warning(
                "Track failed early; retrying with alt format | "
                "query=%r elapsed=%.1fs", track.query, elapsed)
            await self._notify(
                player,
                "⚠️ الأغنية وقفت بسرعة وما طلع صوت، أعيد استخراجها "
                "بصيغة ثانية وأشغّلها من جديد…")
            await asyncio.sleep(RESOLVE_ATTEMPT_DELAY_SECONDS)
            retry = await self.resolver(
                track.query, requester=track.requester,
                format_override=ALT_FORMAT) \
                if self._resolver_accepts_format() else None
            if retry is not None:
                await self._start(guild, vc, retry)
                return
            player.last_error = player.last_error or "early end + retry failed"
            await self._notify(
                player,
                "❌ ما اشتغل الصوت حتى بعد إعادة المحاولة. اكتب "
                "«تشخيص الصوت» وأعطيك الحالة الحقيقية، وجرّب أغنية ثانية.")
        elif failed_early:
            await self._notify(
                player,
                "❌ وقف الصوت مرة ثانية بسرعة. اكتب «تشخيص الصوت» "
                "وأعطيك الحالة الحقيقية من اللوق.")
        if player.queue:
            await self._start(guild, vc, player.queue.popleft())
        else:
            self._schedule_idle(guild)

    def _resolver_accepts_format(self):
        try:
            import inspect
            return "format_override" in inspect.signature(
                self.resolver).parameters
        except (TypeError, ValueError):
            return False

    async def restart_current(self, guild):
        """Re-resolve + replay current track (silent-voice repair)."""
        player = self.player(guild.id)
        vc = guild.voice_client
        track = player.current
        if not track or not vc or not vc.is_connected():
            return False
        player.intentional_stop = True
        if vc.is_playing() or vc.is_paused():
            vc.stop()
            await asyncio.sleep(0.3)
        retry = None
        if track.query and self._resolver_accepts_format():
            retry = await self.resolver(
                track.query, requester=track.requester,
                format_override=ALT_FORMAT)
        await self._start(guild, vc, retry or track)
        return True

    def diagnostics(self, guild):
        """Real voice state for «تشخيص الصوت» — no invented values."""
        player = self.player(guild.id)
        vc = guild.voice_client if guild else None
        found, version = ffmpeg_probe(self.ffmpeg_path)
        elapsed = (time.monotonic() - player.started_at
                   if player.current and player.started_at else 0)
        return {
            "connected": bool(vc and vc.is_connected()),
            "channel": getattr(getattr(vc, "channel", None), "name", ""),
            "playing": bool(vc and vc.is_playing()),
            "paused": bool(vc and vc.is_paused()),
            "current": player.current.title if player.current else "",
            "elapsed": int(elapsed),
            "duration": player.current.duration if player.current else 0,
            "volume": int(player.volume * 100),
            "queue": len(player.queue),
            "ffmpeg_found": found,
            "ffmpeg_version": version,
            "yt_dlp": yt_dlp is not None,
            "pynacl": _NACL_OK,
            "davey": _DAVEY_OK,
            "opus": opus_loaded(),
            "last_error": player.last_error,
            "resolve_error": LAST_RESOLVE_ERROR["error"],
            "resolve_cause": LAST_RESOLVE_ERROR["cause"],
            "stages": list(player.stage_log)[-6:],
            "likely_cause": self._likely_cause(player, vc, found),
        }

    def _likely_cause(self, player, vc, ffmpeg_found):
        if not ffmpeg_found:
            return ("ffmpeg مو موجود — ارفع requirements.txt نسخة 5.6 "
                    "وأعد التشغيل، يثبّت imageio-ffmpeg تلقائيًا")
        if yt_dlp is None:
            return "yt-dlp مو مثبّتة — ارفع requirements.txt 5.6 وأعد التشغيل"
        if not _NACL_OK or not _DAVEY_OK:
            return "PyNaCl/davey ناقصة — ارفع requirements.txt 5.6 وأعد التشغيل"
        if not opus_loaded():
            return "مكتبة opus ما تحمّلت على الاستضافة"
        if LAST_RESOLVE_ERROR["cause"]:
            return LAST_RESOLVE_ERROR["cause"]
        if vc and vc.is_connected() and vc.is_playing() \
                and player.current:
            return ("البوت يرسل صوتًا فعليًا الحين؛ إن ما سمعت شي "
                    "تأكد إنك بنفس الروم وسماعاتك شغالة وصوت البوت "
                    "مو مكتوم عندك")
        if player.last_error:
            return classify_extract_error(player.last_error)
        return "ما فيه خطأ مسجل بعد — شغّل أغنية وارجع للتشخيص"

    def _schedule_idle(self, guild):
        player = self.player(guild.id)
        self._cancel_idle(player)

        async def _idle():
            try:
                await asyncio.sleep(self.idle_seconds)
                vc = guild.voice_client
                if vc and vc.is_connected() and not vc.is_playing() \
                        and not vc.is_paused():
                    await vc.disconnect()
                    if player.text_channel is not None:
                        await player.text_channel.send(
                            "طلعت من الفويس عشان ما فيه شي يشتغل 👋 "
                            "قول «ادخل الفويس» وأرجع.")
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        player.idle_task = asyncio.ensure_future(_idle())

    @staticmethod
    def _cancel_idle(player):
        if player.idle_task and not player.idle_task.done():
            player.idle_task.cancel()
        player.idle_task = None

    # ------------------------------------------------------------ controls
    def skip(self, guild):
        vc = guild.voice_client
        if vc and (vc.is_playing() or vc.is_paused()):
            self.player(guild.id).intentional_stop = True
            vc.stop()  # after-callback advances the queue
            return True
        return False

    async def stop(self, guild):
        player = self.player(guild.id)
        player.queue.clear()
        player.intentional_stop = True
        player.current = None
        vc = guild.voice_client
        if vc and (vc.is_playing() or vc.is_paused()):
            vc.stop()
        self._schedule_idle(guild)

    async def leave(self, guild):
        player = self.player(guild.id)
        player.queue.clear()
        player.intentional_stop = True
        player.current = None
        self._cancel_idle(player)
        vc = guild.voice_client
        if vc and vc.is_connected():
            await vc.disconnect()
            return True
        return False

    def pause(self, guild):
        vc = guild.voice_client
        if vc and vc.is_playing():
            vc.pause()
            return True
        return False

    def resume(self, guild):
        vc = guild.voice_client
        if vc and vc.is_paused():
            vc.resume()
            return True
        return False

    def set_volume(self, guild, percent):
        player = self.player(guild.id)
        player.volume = max(0.0, min(1.0, percent / 100))
        # 5.5: opus source has no live volume knob (that was the PCM
        # transformer we removed for CPU); stored value applies to
        # the next track's encode. Passthrough keeps source level.
        return int(player.volume * 100)


# -------------------------------------------------------------------- UI
def now_playing_embed(track, player=None):
    fields = [("المدة", track.duration_text(), True)]
    if track.requester:
        fields.append(("طلبها", track.requester, True))
    if player is not None:
        fields.append(("بالقائمة", str(len(player.queue)), True))
        fields.append(("الصوت", f"{int(player.volume * 100)}%", True))
    title = f"🎵 {track.title}"[:256]
    desc = f"[رابط الأغنية]({track.webpage_url})" if track.webpage_url else None
    return bui.make_embed(title, desc, bui.BRAND, fields=fields,
                          thumbnail=track.thumbnail or None)


def queue_embed(player):
    lines = []
    if player.current:
        lines.append(f"▶️ الحين: **{player.current.title}**")
    for i, track in enumerate(list(player.queue)[:10], 1):
        lines.append(f"{i}. **{track.title}** ({track.duration_text()})")
    if len(player.queue) > 10:
        lines.append(f"…و{len(player.queue) - 10} زيادة")
    return bui.make_embed("🎧 قائمة التشغيل",
                          "\n".join(lines) or "القائمة فاضية، قول «شغل اغنية عشوائية» 🎵")


class MusicControls(discord.ui.View):
    async def on_error(self, interaction, error, item):
        logger.exception("MusicControls error", exc_info=error)
        try:
            await interaction.response.send_message(
                "صار خطأ بسيط بأزرار الموسيقى، ما طاح البوت 🙏",
                ephemeral=True)
        except Exception:
            pass

    def __init__(self, manager, guild_id):
        super().__init__(timeout=3600)
        self.manager = manager
        self.guild_id = guild_id

    def _guild(self, interaction):
        return interaction.guild

    @discord.ui.button(label="⏸️ إيقاف مؤقت", style=discord.ButtonStyle.secondary)
    async def pause_btn(self, interaction, button):
        guild = self._guild(interaction)
        if guild is None:
            await interaction.response.send_message(
                "الفويس بالسيرفرات بس 🙏", ephemeral=True)
            return
        if self.manager.pause(guild):
            button.label = "▶️ أكمل"
        elif self.manager.resume(guild):
            button.label = "⏸️ إيقاف مؤقت"
        await interaction.response.edit_message(view=self)

    @discord.ui.button(label="⏭️ التالية", style=discord.ButtonStyle.secondary)
    async def skip_btn(self, interaction, button):
        guild = self._guild(interaction)
        skipped = self.manager.skip(guild) if guild else False
        await interaction.response.send_message(
            "⏭️ تخطيتها" if skipped else "ما فيه شي يشتغل الحين",
            ephemeral=True)

    @discord.ui.button(label="🎲 عشوائية", style=discord.ButtonStyle.primary)
    async def random_btn(self, interaction, button):
        guild = self._guild(interaction)
        vc = guild.voice_client
        if not vc or not vc.is_connected():
            await interaction.response.send_message(
                "أنا مو بالفويس الحين 🙏", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)
        status, track = await self.manager.play_random(
            guild, vc.channel, interaction.channel,
            requester=interaction.user.display_name)
        await interaction.followup.send(
            f"🎲 {'أضفتها للقائمة' if status == 'queued' else 'شغلتها'}: "
            f"**{track.title}**" if track else "ما لقيت أغنية، جرّب ثاني 🙏",
            ephemeral=True)

    @discord.ui.button(label="⏹️ إيقاف", style=discord.ButtonStyle.danger)
    async def stop_btn(self, interaction, button):
        guild = self._guild(interaction)
        if guild is not None:
            await self.manager.stop(guild)
        await interaction.response.send_message("⏹️ وقفت كل شي", ephemeral=True)
