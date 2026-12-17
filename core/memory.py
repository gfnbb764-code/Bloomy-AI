import sqlite3
import threading
import os

from config import Config


class Memory:

    def __init__(self):

        os.makedirs(
            os.path.dirname(Config.DATABASE_PATH),
            exist_ok=True
        )

        self.connection = sqlite3.connect(
            Config.DATABASE_PATH,
            check_same_thread=False,
            timeout=20
        )

        self.connection.row_factory = sqlite3.Row

        self.lock = threading.RLock()

        self.create_tables()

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
                CREATE INDEX IF NOT EXISTS
                idx_messages_user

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

    # -----------------------------
    # Message Memory
    # -----------------------------

    def add_message(
        self,
        guild_id: int,
        user_id: int,
        role: str,
        content: str
    ):

        if role not in ("user", "assistant"):
            raise ValueError("Invalid message role")

        with self.lock:

            cursor = self.connection.cursor()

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
                Config.MEMORY_LIMIT
            ))

            self.connection.commit()

    def get_history(
        self,
        guild_id: int,
        user_id: int
    ):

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
                Config.MEMORY_LIMIT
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

    # -----------------------------
    # Settings System
    # -----------------------------

    def set_setting(
        self,
        scope: str,
        key: str,
        value
    ):

        if value is None:
            value = ""

        with self.lock:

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

    # -----------------------------
    # Scope Helpers
    # -----------------------------

    @staticmethod
    def guild_scope(guild_id: int):

        return f"guild:{guild_id}"

    @staticmethod
    def user_scope(
        guild_id: int,
        user_id: int
    ):

        return f"user:{guild_id}:{user_id}"

    # -----------------------------
    # User Language
    # -----------------------------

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

    # -----------------------------
    # Channel Configuration
    # -----------------------------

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

    # -----------------------------
    # Database Shutdown
    # -----------------------------

    def close(self):

        with self.lock:

            self.connection.close()
