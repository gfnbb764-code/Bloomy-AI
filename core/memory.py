import os
import sqlite3
import threading

from config import Config


class Memory:
    MEMORY_MODES = {
        "short": 10,
        "normal": 50,
        "long": 200,
        "professional": 500,
        "complex": 500,
    }

    def __init__(self):
        directory = os.path.dirname(Config.DATABASE_PATH)

        if directory:
            os.makedirs(directory, exist_ok=True)

        self.lock = threading.RLock()

        self.connection = sqlite3.connect(
            Config.DATABASE_PATH,
            check_same_thread=False,
            timeout=30,
        )

        self.connection.row_factory = sqlite3.Row

        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute("PRAGMA busy_timeout=30000")
        self.connection.execute("PRAGMA foreign_keys=ON")

        self._closed = False

        self.create_tables()

    # =====================================
    # DATABASE TABLES
    # =====================================

    def create_tables(self):
        with self.lock:
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    guild_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    personality TEXT NOT NULL DEFAULT '__default__'
                );

                CREATE INDEX IF NOT EXISTS idx_messages_user
                ON messages(guild_id, user_id, id);

                CREATE TABLE IF NOT EXISTS settings (
                    scope TEXT NOT NULL,
                    setting_key TEXT NOT NULL,
                    setting_value TEXT,
                    PRIMARY KEY(scope, setting_key)
                );
            """)

            columns = {
                row[1]
                for row in self.connection.execute(
                    "PRAGMA table_info(messages)"
                )
            }

            if "personality" not in columns:
                self.connection.execute("""
                    ALTER TABLE messages
                    ADD COLUMN personality TEXT NOT NULL DEFAULT '__default__'
                """)

            self.connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_personality
                ON messages(guild_id, user_id, personality, id)
            """)

            self.connection.commit()

    # =====================================
    # SCOPES
    # =====================================

    @staticmethod
    def guild_scope(guild_id):
        return f"guild:{int(guild_id)}"

    @staticmethod
    def user_scope(guild_id, user_id):
        return f"user:{int(guild_id)}:{int(user_id)}"

    # =====================================
    # SETTINGS
    # =====================================

    def get_setting(self, scope, key, default=None):
        with self.lock:
            row = self.connection.execute("""
                SELECT setting_value
                FROM settings
                WHERE scope=? AND setting_key=?
            """, (str(scope), str(key))).fetchone()

            return default if row is None else row["setting_value"]

    def set_setting(self, scope, key, value):
        value = "" if value is None else str(value)

        with self.lock:
            self.connection.execute("""
                INSERT INTO settings(
                    scope,
                    setting_key,
                    setting_value
                )
                VALUES(?, ?, ?)

                ON CONFLICT(scope, setting_key)
                DO UPDATE SET setting_value=excluded.setting_value
            """, (str(scope), str(key), value))

            self.connection.commit()

    def delete_setting(self, scope, key):
        with self.lock:
            self.connection.execute("""
                DELETE FROM settings
                WHERE scope=? AND setting_key=?
            """, (str(scope), str(key)))

            self.connection.commit()

    def get_all_settings(self, scope):
        with self.lock:
            rows = self.connection.execute("""
                SELECT setting_key, setting_value
                FROM settings
                WHERE scope=?
            """, (str(scope),)).fetchall()

            return {
                row["setting_key"]: row["setting_value"]
                for row in rows
            }

    # =====================================
    # MEMORY MODE
    # =====================================

    def get_memory_mode(self, guild_id, user_id):
        user_scope = self.user_scope(guild_id, user_id)
        guild_scope = self.guild_scope(guild_id)

        mode = self.get_setting(user_scope, "memory_mode")

        if not mode:
            mode = self.get_setting(
                guild_scope,
                "memory_mode",
                Config.DEFAULT_MEMORY_MODE,
            )

        if mode not in self.MEMORY_MODES:
            return Config.DEFAULT_MEMORY_MODE

        return mode

    def set_memory_mode(self, guild_id, user_id, mode):
        if mode not in self.MEMORY_MODES:
            raise ValueError("Invalid memory mode")

        self.set_setting(
            self.user_scope(guild_id, user_id),
            "memory_mode",
            mode,
        )

    def get_memory_limit(self, guild_id, user_id):
        mode = self.get_memory_mode(guild_id, user_id)

        return self.MEMORY_MODES[mode]

    # =====================================
    # ADD MESSAGE
    # =====================================

    def add_message(
        self,
        guild_id,
        user_id,
        role,
        content,
        personality="__default__",
    ):
        if role not in ("user", "assistant"):
            raise ValueError("Invalid message role")

        content = str(content).strip()

        if not content:
            return

        personality = str(personality or "__default__")

        limit = self.get_memory_limit(guild_id, user_id)

        with self.lock:
            try:
                self.connection.execute("""
                    INSERT INTO messages(
                        guild_id,
                        user_id,
                        role,
                        content,
                        personality
                    )
                    VALUES(?, ?, ?, ?, ?)
                """, (
                    int(guild_id),
                    int(user_id),
                    role,
                    content,
                    personality,
                ))

                self.connection.execute("""
                    DELETE FROM messages
                    WHERE guild_id=?
                    AND user_id=?
                    AND personality=?
                    AND id NOT IN (
                        SELECT id
                        FROM messages
                        WHERE guild_id=?
                        AND user_id=?
                        AND personality=?
                        ORDER BY id DESC
                        LIMIT ?
                    )
                """, (
                    int(guild_id),
                    int(user_id),
                    personality,
                    int(guild_id),
                    int(user_id),
                    personality,
                    limit,
                ))

                self.connection.commit()

            except Exception:
                self.connection.rollback()
                raise

    # =====================================
    # GET HISTORY
    # =====================================

    def get_history(
        self,
        guild_id,
        user_id,
        limit=None,
        personality="__default__",
    ):
        if limit is None:
            limit = self.get_memory_limit(guild_id, user_id)

        limit = max(1, min(int(limit), 500))

        personality = str(personality or "__default__")

        with self.lock:
            rows = self.connection.execute("""
                SELECT role, content
                FROM messages
                WHERE guild_id=?
                AND user_id=?
                AND personality=?
                ORDER BY id DESC
                LIMIT ?
            """, (
                int(guild_id),
                int(user_id),
                personality,
                limit,
            )).fetchall()

        rows.reverse()

        return [
            {
                "role": row["role"],
                "content": row["content"],
            }
            for row in rows
        ]

    # =====================================
    # CLEAR HISTORY
    # =====================================

    def clear_history(
        self,
        guild_id,
        user_id,
        personality=None,
    ):
        with self.lock:
            if personality is None:
                self.connection.execute("""
                    DELETE FROM messages
                    WHERE guild_id=? AND user_id=?
                """, (
                    int(guild_id),
                    int(user_id),
                ))

            else:
                self.connection.execute("""
                    DELETE FROM messages
                    WHERE guild_id=?
                    AND user_id=?
                    AND personality=?
                """, (
                    int(guild_id),
                    int(user_id),
                    str(personality),
                ))

            self.connection.commit()

    # =====================================
    # MESSAGE COUNT
    # =====================================

    def get_message_count(
        self,
        guild_id,
        user_id,
        personality=None,
    ):
        with self.lock:
            if personality is None:
                row = self.connection.execute("""
                    SELECT COUNT(*) AS n
                    FROM messages
                    WHERE guild_id=? AND user_id=?
                """, (
                    int(guild_id),
                    int(user_id),
                )).fetchone()

            else:
                row = self.connection.execute("""
                    SELECT COUNT(*) AS n
                    FROM messages
                    WHERE guild_id=?
                    AND user_id=?
                    AND personality=?
                """, (
                    int(guild_id),
                    int(user_id),
                    str(personality),
                )).fetchone()

            return int(row["n"])

    # =====================================
    # LANGUAGE
    # =====================================

    def get_language(self, guild_id, user_id):
        return self.get_setting(
            self.user_scope(guild_id, user_id),
            "language",
            Config.DEFAULT_LANGUAGE,
        )

    def set_language(self, guild_id, user_id, language):
        self.set_setting(
            self.user_scope(guild_id, user_id),
            "language",
            language,
        )

    # =====================================
    # BOT CHANNEL
    # =====================================

    def get_bot_channel(self, guild_id):
        value = self.get_setting(
            self.guild_scope(guild_id),
            "bot_channel",
        )

        try:
            return int(value) if value else None

        except (TypeError, ValueError):
            return None

    def set_bot_channel(self, guild_id, channel_id):
        self.set_setting(
            self.guild_scope(guild_id),
            "bot_channel",
            int(channel_id),
        )

    # =====================================
    # DATABASE STATS
    # =====================================

    def get_database_stats(self):
        with self.lock:
            messages = self.connection.execute(
                "SELECT COUNT(*) FROM messages"
            ).fetchone()[0]

            settings = self.connection.execute(
                "SELECT COUNT(*) FROM settings"
            ).fetchone()[0]

        return {
            "messages": messages,
            "settings": settings,
        }

    # =====================================
    # CLOSE DATABASE
    # =====================================

    def close(self):
        with self.lock:
            if not self._closed:
                self.connection.commit()
                self.connection.close()
                self._closed = True
