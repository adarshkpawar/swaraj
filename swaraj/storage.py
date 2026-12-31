"""Optional local chat history in SQLite."""
import sqlite3
import threading
import time

from . import paths


class History:
    def __init__(self, file=None):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(file or paths.data_dir() / "history.db"), check_same_thread=False)
        self._db.execute("PRAGMA secure_delete = ON")
        self._db.execute("CREATE TABLE IF NOT EXISTS conversations("
                         "id INTEGER PRIMARY KEY, created REAL, title TEXT)")
        self._db.execute("CREATE TABLE IF NOT EXISTS messages("
                         "id INTEGER PRIMARY KEY, conversation INTEGER, role TEXT, content TEXT, created REAL)")
        self._db.commit()

    def add(self, conversation, role: str, content: str) -> int:
        with self._lock:
            if conversation is None:
                cursor = self._db.execute("INSERT INTO conversations(created, title) VALUES(?, ?)",
                                          (time.time(), content[:60]))
                conversation = cursor.lastrowid
            self._db.execute("INSERT INTO messages(conversation, role, content, created) VALUES(?,?,?,?)",
                             (conversation, role, content, time.time()))
            self._db.commit()
            return conversation

    def conversations(self) -> list:
        with self._lock:
            return self._db.execute("SELECT id, created, title FROM conversations ORDER BY id DESC").fetchall()

    def messages(self, conversation: int) -> list:
        with self._lock:
            rows = self._db.execute("SELECT role, content FROM messages WHERE conversation=? ORDER BY id",
                                    (conversation,)).fetchall()
        return [{"role": role, "content": content} for role, content in rows]

    def delete(self, conversation: int) -> None:
        with self._lock:
            self._db.execute("DELETE FROM messages WHERE conversation=?", (conversation,))
            self._db.execute("DELETE FROM conversations WHERE id=?", (conversation,))
            self._db.commit()

    def delete_all(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM messages")
            self._db.execute("DELETE FROM conversations")
            self._db.commit()
            self._db.execute("VACUUM")

    def close(self) -> None:
        self._db.close()
