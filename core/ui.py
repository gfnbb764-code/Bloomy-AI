"""BloomyAI 5.0 Discord UI: consistent embeds, help sections, pagination."""
import discord
from datetime import datetime, timezone

BRAND = discord.Color.from_rgb(155, 89, 182)      # Bloomy purple
SUCCESS = discord.Color.from_rgb(46, 204, 113)
ERROR = discord.Color.from_rgb(231, 76, 60)
WARNING = discord.Color.from_rgb(241, 196, 15)
FOOTER = "Bloomy AI 🌸"

def make_embed(title, description=None, color=BRAND, fields=None, thumbnail=None, footer=FOOTER):
    embed = discord.Embed(title=title, description=description, color=color,
                          timestamp=datetime.now(timezone.utc))
    for name, value, inline in (fields or []):
        embed.add_field(name=name, value=str(value)[:1024], inline=inline)
    if thumbnail:
        embed.set_thumbnail(url=thumbnail)
    embed.set_footer(text=footer)
    return embed

def success_embed(title, description=None):
    return make_embed("✅ " + title, description, SUCCESS)

def error_embed(title, description=None):
    return make_embed("⛔ " + title, description, ERROR)

def warning_embed(title, description=None):
    return make_embed("⚠️ " + title, description, WARNING)

HELP_SECTIONS = {
    "chat": ("💬 المحادثة والذكاء",
             "`/chat` `/search` `/analyze` `/imagine` `/summarize` `/translate`\n"
             "وبالكلام الطبيعي: «سو صورة قطة»، «وش آخر أخبار اليوم؟»، «ذكرني بعد ساعة»، "
             "«قول نكتة»، «ارم عملة». يرد عليك عامي بلغتك أيًا كانت."),
    "fun": ("🎮 الترفيه والمستويات",
            "`/rank` `/leaderboard` `/poll` `/coin` `/dice` `/eightball` `/giveaway` `/quote`\n"
            "تكسب XP مع كل رسالة وترتفع مستوياتك."),
    "server": ("🛠️ إدارة السيرفر",
               "`/setup` `/welcome` `/automod` `/permissions` `/nickname` `/botprofile`\n"
               "الأونر/Administrator يدير بالكلام: «سو روم اسمه ألعاب»، «اصنع كل شي»، "
               "«غير نكنيمي». الحذف يطلب تأكيدًا."),
    "music": ("🎧 الفويس والموسيقى",
              "`/join` `/play` `/random` `/skip` `/stop` `/pause` `/resume` "
              "`/queue` `/nowplaying` `/volume` `/leave`\n"
              "وبالكلام: «ادخل الفويس»، «شغل اغنية عشوائية»، "
              "«ادخل فويس لحالك وشغل اغنية»، «شغل فيروز»، «التالي»، «اطلع من الفويس»."),
    "checkin": ("👋 السؤال عنك",
                "`/checkin` — أمنشن صاحب السيرفر وأسأل عنه من وقت لوقت.\n"
                "بالكلام: «منشني الحين»، «وقف المنشنات»، «اسأل عني كل شوي»."),
    "settings": ("⚙️ الإعدادات",
                 "`/profile` `/personalities` `/personality` `/language` `/dialect` "
                 "`/memory_mode` `/memory` `/model` `/models` `/stats` `/ping` `/clear`"),
    "limits": ("📌 حدود صريحة",
               "ما أقدر أعدّل بروفايل حسابك (اسمك/صورتك/البنر/البايو) — ديسكورد يمنع أي بوت من ذا. "
               "أقدر أعدّل بروفايلي أنا، ونكنيمك داخل السيرفر، ورتبك ضمن التسلسل."),
}

def help_embed(section="chat"):
    title, body = HELP_SECTIONS.get(section, HELP_SECTIONS["chat"])
    return make_embed("🌸 أوامر Bloomy AI", f"**{title}**\n{body}")

def help_menu_options():
    return [discord.SelectOption(label=title, value=key) for key, (title, _) in HELP_SECTIONS.items()]

def rank_embed(user_name, level, xp, in_level, needed, messages, rank, avatar=None):
    bar_len = 12
    filled = int(bar_len * in_level / needed) if needed else bar_len
    bar = "█" * filled + "░" * (bar_len - filled)
    return make_embed(f"🏆 مستوى {user_name}", None, BRAND, fields=[
        ("المستوى", f"**{level}**", True), ("الترتيب", f"#{rank}", True),
        ("XP الكلي", str(xp), True), ("الرسائل", str(messages), True),
        ("التقدم للمستوى الجاي", f"{bar} {in_level}/{needed}", False),
    ], thumbnail=avatar)

def leaderboard_embed(rows):
    lines = []
    medals = ["🥇", "🥈", "🥉"]
    for i, (name, level, xp) in enumerate(rows):
        lines.append(f"{medals[i] if i < 3 else f'#{i+1}'} **{name}** — مستوى {level} ({xp} XP)")
    return make_embed("🏆 لوحة الصدارة", "\n".join(lines) or "لسى ما أحد كسب XP، اكتب وابدأ!")

def poll_embed(question, options, votes):
    total = sum(votes) or 0
    lines = []
    for i, (opt, v) in enumerate(zip(options, votes)):
        pct = int(100 * v / total) if total else 0
        lines.append(f"{i+1}. **{opt}** — {v} صوت ({pct}%)")
    return make_embed("📊 " + question, "\n".join(lines) + f"\n\nالمجموع: {total} صوت")

def giveaway_embed(prize, ends_text, entries, host_name):
    return make_embed("🎁 سحب!", f"الجائزة: **{prize}**\nينتهي: {ends_text}\n"
                      f"المشاركون: {len(entries)}\nالمضيف: {host_name}\nاضغط الزر للمشاركة 👇",
                      discord.Color.gold())

def welcome_embed(member_name, server_name, text=None, avatar=None):
    body = text or f"هلا والله **{member_name}**! نورت **{server_name}** 🌸"
    body = body.replace("{user}", member_name).replace("{server}", server_name)
    return make_embed("👋 عضو جديد!", body, SUCCESS, thumbnail=avatar)

def paginate(items, page=0, per_page=10):
    pages = max(1, (len(items) + per_page - 1) // per_page)
    page = max(0, min(page, pages - 1))
    return items[page * per_page:(page + 1) * per_page], page, pages
