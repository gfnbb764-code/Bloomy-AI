import sqlite3
import threading
import os

from config import Config


class Memory:

    MEMORY_MODES = {
        "short": 10,
        "normal": 50,
        "long": 200,
        "professional": 500
    }

    def __init__(self):

        database_path = Config.DATABASE_PATH

        database_directory = os.path.dirname(database_path)

        if database_directory:
            os.makedirs(database_directory, exist_ok=True)

        self.connection = sqlite3.connect(
            database_path,
            check_same_thread=False,
            timeout=30
        )

        self.connection.row_factory = sqlite3.Row

        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute("PRAGMA busy_timeout=30000")

        self.lock = threading.RLock()

        self.create_tables()

    # =====================================
    # DATABASE TABLES
    # =====================================

    def create_tables(self):

        with self.lock:

            cursor = self.connection.cursor()

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    guild_id INTEGER NOT NULL,

                    user_id INTEGER NOT NULL,

                    role TEXT NOT NULL,

                    content TEXT NOT NULL,

                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

                )
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_user

                ON messages(guild_id, user_id, id)
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS settings (

                    scope TEXT NOT NULL,

                    setting_key TEXT NOT NULL,

                    setting_value TEXT,

                    PRIMARY KEY(scope, setting_key)

                )
            """)

            self.connection.commit()

    # =====================================
    # MEMORY MODE SYSTEM
    # =====================================

    def get_memory_mode(self, guild_id, user_id):

        user_scope = self.user_scope(guild_id, user_id)

        guild_scope = self.guild_scope(guild_id)

        mode = self.get_setting(
            user_scope,
            "memory_mode"
        )

        if not mode:
            mode = self.get_setting(
                guild_scope,
                "memory_mode",
                "normal"
            )

        if mode not in self.MEMORY_MODES:
            mode = "normal"

        return mode

    def set_memory_mode(self, guild_id, user_id, mode):

        if mode not in self.MEMORY_MODES:
            raise ValueError("Invalid memory mode")

        self.set_setting(
            self.user_scope(guild_id, user_id),
            "memory_mode",
            mode
        )

    def get_memory_limit(self, guild_id, user_id):

        mode = self.get_memory_mode(guild_id, user_id)

        return self.MEMORY_MODES[mode]

    # =====================================
    # MESSAGE MEMORY
    # =====================================

    def add_message(
        self,
        guild_id: int,
        user_id: int,
        role: str,
        content: str
    ):

        if role not in ("user", "assistant"):
            raise ValueError("Invalid message role")

        if not isinstance(content, str):
            content = str(content)

        if not content.strip():
            return

        memory_limit = self.get_memory_limit(
            guild_id,
            user_id
        )

        with self.lock:

            cursor = self.connection.cursor()

            try:

                cursor.execute("""
                    INSERT INTO messages (
                        guild_id,
                        user_id,
                        role,
                        content
                    )

                    VALUES (?, ?, ?, ?)

                """, (
                    guild_id,
                    user_id,
                    role,
                    content
                ))

                cursor.execute("""
                    DELETE FROM messages

                    WHERE guild_id = ?

                    AND user_id = ?

                    AND id NOT IN (

                        SELECT id

                        FROM messages

                        WHERE guild_id = ?

                        AND user_id = ?

                        ORDER BY id DESC

                        LIMIT ?

                    )

                """, (
                    guild_id,
                    user_id,
                    guild_id,
                    user_id,
                    memory_limit
                ))

                self.connection.commit()

            except Exception:

                self.connection.rollback()
                raise

    def get_history(
        self,
        guild_id: int,
        user_id: int,
        limit=None
    ):

        if limit is None:

            limit = self.get_memory_limit(
                guild_id,
                user_id
            )

        limit = max(1, min(int(limit), 500))

        with self.lock:

            cursor = self.connection.cursor()

            cursor.execute("""
                SELECT role, content

                FROM messages

                WHERE guild_id = ?

                AND user_id = ?

                ORDER BY id DESC

                LIMIT ?

            """, (
                guild_id,
                user_id,
                limit
            ))

            rows = cursor.fetchall()

            rows.reverse()

            return [
                {
                    "role": row["role"],
                    "content": row["content"]
                }

                for row in rows
            ]

    def clear_history(
        self,
        guild_id: int,
        user_id: int
    ):

        with self.lock:

            self.connection.execute("""
                DELETE FROM messages

                WHERE guild_id = ?

                AND user_id = ?

            """, (
                guild_id,
                user_id
            ))

            self.connection.commit()

    def get_message_count(
        self,
        guild_id: int,
        user_id: int
    ):

        with self.lock:

            cursor = self.connection.cursor()

            cursor.execute("""
                SELECT COUNT(*)

                FROM messages

                WHERE guild_id = ?

                AND user_id = ?

            """, (
                guild_id,
                user_id
            ))

            return cursor.fetchone()[0]

    # =====================================
    # SETTINGS SYSTEM
    # =====================================

    def set_setting(
        self,
        scope: str,
        key: str,
        value
    ):

        if value is None:
            value = ""

        with self.lock:

            try:

                self.connection.execute("""
                    INSERT INTO settings (
                        scope,
                        setting_key,
                        setting_value
                    )

                    VALUES (?, ?, ?)

                    ON CONFLICT(scope, setting_key)

                    DO UPDATE SET

                        setting_value = excluded.setting_value

                """, (
                    scope,
                    key,
                    str(value)
                ))

                self.connection.commit()

            except Exception:

                self.connection.rollback()
                raise

    def get_setting(
        self,
        scope: str,
        key: str,
        default=None
    ):

        with self.lock:

            cursor = self.connection.cursor()

            cursor.execute("""
                SELECT setting_value

                FROM settings

                WHERE scope = ?

                AND setting_key = ?

            """, (
                scope,
                key
            ))

            result = cursor.fetchone()

            if result is None:
                return default

            return result["setting_value"]

    def delete_setting(
        self,
        scope: str,
        key: str
    ):

        with self.lock:

            self.connection.execute("""
                DELETE FROM settings

                WHERE scope = ?

                AND setting_key = ?

            """, (
                scope,
                key
            ))

            self.connection.commit()

    def get_all_settings(self, scope: str):

        with self.lock:

            cursor = self.connection.cursor()

            cursor.execute("""
                SELECT setting_key, setting_value

                FROM settings

                WHERE scope = ?

            """, (scope,))

            return {
                row["setting_key"]: row["setting_value"]

                for row in cursor.fetchall()
            }

    # =====================================
    # SCOPE HELPERS
    # =====================================

    @staticmethod
    def guild_scope(guild_id: int):

        return f"guild:{guild_id}"

    @staticmethod
    def user_scope(
        guild_id: int,
        user_id: int
    ):

        return f"user:{guild_id}:{user_id}"

    # =====================================
    # USER LANGUAGE
    # =====================================

    def get_language(
        self,
        guild_id: int,
        user_id: int
    ):

        return self.get_setting(
            self.user_scope(guild_id, user_id),
            "language",
            Config.DEFAULT_LANGUAGE
        )

    def set_language(
        self,
        guild_id: int,
        user_id: int,
        language: str
    ):

        self.set_setting(
            self.user_scope(guild_id, user_id),
            "language",
            language
        )

    # =====================================
    # CHANNEL CONFIGURATION
    # =====================================

    def set_bot_channel(
        self,
        guild_id: int,
        channel_id: int
    ):

        self.set_setting(
            self.guild_scope(guild_id),
            "bot_channel",
            channel_id
        )

    def get_bot_channel(self, guild_id: int):

        value = self.get_setting(
            self.guild_scope(guild_id),
            "bot_channel"
        )

        return int(value) if value else None

    # =====================================
    # DATABASE STATISTICS
    # =====================================

    def get_database_stats(self):

        with self.lock:

            cursor = self.connection.cursor()

            cursor.execute("""
                SELECT COUNT(*) FROM messages
            """)

            total_messages = cursor.fetchone()[0]

            cursor.execute("""
                SELECT COUNT(*) FROM settings
            """)

            total_settings = cursor.fetchone()[0]

            return {
                "messages": total_messages,
                "settings": total_settings
            }

    # =====================================
    # DATABASE SHUTDOWN
    # =====================================

    def close(self):

        with self.lock:

            if self.connection:

                self.connection.commit()
                self.connection.close()
