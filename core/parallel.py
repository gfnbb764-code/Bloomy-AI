"""Parallel group chat helpers (5.2): no queue, smart per-speaker context.

Multiple members can talk to Bloomy at once. Each message runs as its
own asyncio task; the only limits are a short per-user anti-spam
cooldown, a fair per-user in-flight cap (so one member cannot hog every
slot), and a high global concurrency cap in the brain. Replies are
message-references to the exact message they answer, and the prompt
labels every speaker by name so answers never mix between members.
"""


class InflightTracker:
    """Per-user in-flight request counter with a fair cap."""

    def __init__(self, max_per_user=3):
        self.max_per_user = max(1, int(max_per_user))
        self._counts = {}

    def try_acquire(self, user_id):
        count = self._counts.get(user_id, 0)
        if count >= self.max_per_user:
            return False
        self._counts[user_id] = count + 1
        return True

    def release(self, user_id):
        count = self._counts.get(user_id, 0) - 1
        if count > 0:
            self._counts[user_id] = count
        else:
            self._counts.pop(user_id, None)

    def count(self, user_id):
        return self._counts.get(user_id, 0)

    @property
    def total(self):
        return sum(self._counts.values())


def format_group_prompt(group_lines, current_name, prompt):
    """Prompt with named group context; answer ONLY the current speaker.

    group_lines: ["Name: text", ...] oldest first, including Bloomy's
    own replies labelled as such. Several members may be asking at the
    same time in parallel, so the instruction is explicit: distinguish
    who said what, answer the current message only, and use names
    naturally when it helps clarity.
    """
    if not group_lines:
        return prompt
    return (
        "سياق المحادثة الجماعية الأخيرة (كل سطر باسم قائله، للفهم فقط):\n"
        + "\n".join(group_lines)
        + "\n\nأكثر من عضو ممكن يكلمك بنفس الوقت وكل واحد له رده الخاص. "
        "فرّق بين من قال وش، ولا تخلط أسئلة الأعضاء أو تجاوب سؤال غيرك. "
        f"الرسالة الحالية من {current_name}، جاوب عليها هي بس، "
        "واستعمل اسمه طبيعياً إذا احتجت توضيح:\n"
        f"{current_name}: {prompt}"
    )
