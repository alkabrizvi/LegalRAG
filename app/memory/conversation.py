"""LangChain-backed conversation history and persistent SQLite session memory store."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_session_title(question: str, max_len: int = 56) -> str:
    cleaned = " ".join((question or "").strip().split())
    if not cleaned:
        return "New Legal Session"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _extract_memory_topics(metadata: dict[str, Any] | None) -> list[str]:
    """Extract normalized legal reference tags from turn metadata for session memory."""
    if not metadata:
        return []
    topics: list[str] = []
    patterns = metadata.get("detected_patterns") or {}

    for act in patterns.get("legal_acts") or []:
        if act and act not in topics:
            topics.append(str(act))
    for sec in patterns.get("sections") or []:
        tag = f"Sec. {sec}"
        if tag not in topics:
            topics.append(tag)
    for art in patterns.get("articles") or []:
        tag = f"Art. {art}"
        if tag not in topics:
            topics.append(tag)

    for src in (metadata.get("sources") or [])[:3]:
        act_name = src.get("legal_act") or src.get("document_name")
        sec = src.get("section")
        if act_name and sec:
            tag = f"{act_name} ({sec})"
            if tag not in topics:
                topics.append(tag)
        elif act_name and act_name not in topics:
            topics.append(str(act_name))

    return topics[:16]


class ConversationMemoryManager:
    """Thread-safe session memory using LangChain InMemoryChatMessageHistory + optional SQLite."""

    def __init__(self, max_turns: int = 10, db_path: Path | str | None = None) -> None:
        self._sessions: dict[str, InMemoryChatMessageHistory] = {}
        self._meta: dict[str, dict[str, Any]] = {}
        self._msg_meta: dict[str, list[dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self.max_turns = max_turns
        self.db_path: Path | None = Path(db_path) if db_path is not None else None
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        assert self.db_path is not None
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT 'New Legal Session',
                    memory_topics_json TEXT NOT NULL DEFAULT '[]',
                    summary_text TEXT NOT NULL DEFAULT '',
                    message_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                ON messages(session_id, id);
                """
            )

    def _load_session_from_db(self, session_id: str) -> bool:
        """Load a persisted session into in-memory caches. Caller must hold self._lock."""
        if self.db_path is None:
            return False
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return False

            msg_rows = conn.execute(
                "SELECT role, content, metadata_json, created_at FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()

        history = InMemoryChatMessageHistory()
        msg_meta_list: list[dict[str, Any]] = []
        for m in msg_rows:
            role = m["role"]
            content = m["content"]
            if role == "user":
                history.add_user_message(HumanMessage(content=content))
            else:
                history.add_ai_message(AIMessage(content=content))
            try:
                parsed_meta = json.loads(m["metadata_json"] or "{}")
            except json.JSONDecodeError:
                parsed_meta = {}
            parsed_meta.setdefault("created_at", m["created_at"])
            msg_meta_list.append(parsed_meta)

        try:
            topics = json.loads(row["memory_topics_json"] or "[]")
        except json.JSONDecodeError:
            topics = []

        self._sessions[session_id] = history
        self._msg_meta[session_id] = msg_meta_list
        self._meta[session_id] = {
            "session_id": row["session_id"],
            "title": row["title"],
            "memory_topics": topics,
            "summary_text": row["summary_text"] or "",
            "message_count": len(history.messages),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        return True

    def _ensure_session_unlocked(
        self,
        session_id: str,
        title: str = "New Legal Session",
        persist: bool = True,
    ) -> dict[str, Any]:
        """Ensure session exists in memory (and optionally SQLite). Caller must hold self._lock."""
        if session_id in self._sessions:
            return self._meta[session_id]

        if self._load_session_from_db(session_id):
            return self._meta[session_id]

        now = _utc_now()
        meta = {
            "session_id": session_id,
            "title": title,
            "memory_topics": [],
            "summary_text": "",
            "message_count": 0,
            "created_at": now,
            "updated_at": now,
        }
        self._sessions[session_id] = InMemoryChatMessageHistory()
        self._msg_meta[session_id] = []
        self._meta[session_id] = meta

        if persist and self.db_path is not None:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sessions
                    (session_id, title, memory_topics_json, summary_text, message_count, created_at, updated_at)
                    VALUES (?, ?, '[]', '', 0, ?, ?)
                    """,
                    (session_id, title, now, now),
                )
        return meta

    def create_session(
        self,
        session_id: str | None = None,
        title: str = "New Legal Session",
    ) -> str:
        sid = session_id or str(uuid.uuid4())
        with self._lock:
            self._ensure_session_unlocked(sid, title=title, persist=True)
        return sid

    def session_exists(self, session_id: str) -> bool:
        with self._lock:
            if session_id in self._sessions:
                return True
            return self._load_session_from_db(session_id)

    def get_history(self, session_id: str) -> InMemoryChatMessageHistory:
        with self._lock:
            self._ensure_session_unlocked(session_id, persist=False)
            return self._sessions[session_id]

    def get_recent_messages(self, session_id: str) -> list[BaseMessage]:
        """Return recent messages within max_turns, prefixed by older-turn memory digest if needed."""
        with self._lock:
            if session_id not in self._sessions:
                self._load_session_from_db(session_id)
            history = self._sessions.get(session_id)
            if history is None or not history.messages:
                return []

            msgs = list(history.messages)
            max_msgs = self.max_turns * 2
            if len(msgs) <= max_msgs:
                return msgs

            # Preserve earlier-turn context as a compact SystemMessage digest when window overflows
            older_msgs = msgs[:-max_msgs]
            recent_msgs = msgs[-max_msgs:]
            older_questions = [
                str(m.content).strip()
                for m in older_msgs
                if isinstance(m, HumanMessage) and str(m.content).strip()
            ]
            topics = (self._meta.get(session_id) or {}).get("memory_topics") or []
            digest_parts: list[str] = []
            if topics:
                digest_parts.append(f"Legal provisions referenced earlier: {', '.join(topics[:10])}.")
            if older_questions:
                snippet = "; ".join(q[:100] for q in older_questions[-4:])
                digest_parts.append(f"Earlier questions in this session: {snippet}.")

            if digest_parts:
                return [
                    SystemMessage(content="Earlier Conversation Memory: " + " ".join(digest_parts)),
                    *recent_msgs,
                ]
            return recent_msgs

    def add_exchange(
        self,
        session_id: str,
        user_query: str,
        ai_answer: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = _utc_now()
        assistant_meta = dict(metadata or {})
        assistant_meta.setdefault("created_at", now)
        user_meta = {"created_at": now}

        with self._lock:
            meta = self._ensure_session_unlocked(session_id, persist=True)
            history = self._sessions[session_id]
            msg_meta_list = self._msg_meta.setdefault(session_id, [])

            # Auto-title session from the first user query if still default
            if meta.get("message_count", 0) == 0 or meta.get("title") == "New Legal Session":
                meta["title"] = _make_session_title(user_query)

            history.add_user_message(HumanMessage(content=user_query))
            history.add_ai_message(AIMessage(content=ai_answer))
            msg_meta_list.append(user_meta)
            msg_meta_list.append(assistant_meta)

            # Merge remembered legal topics into session memory
            existing_topics: list[str] = list(meta.get("memory_topics") or [])
            for topic in _extract_memory_topics(assistant_meta):
                if topic not in existing_topics:
                    existing_topics.append(topic)
            meta["memory_topics"] = existing_topics[:20]
            meta["message_count"] = len(history.messages)
            meta["updated_at"] = now
            meta["summary_text"] = self._build_memory_summary_unlocked(session_id)

            if self.db_path is not None:
                with self._connect() as conn:
                    conn.execute(
                        """
                        UPDATE sessions
                        SET title = ?, memory_topics_json = ?, summary_text = ?,
                            message_count = ?, updated_at = ?
                        WHERE session_id = ?
                        """,
                        (
                            meta["title"],
                            json.dumps(meta["memory_topics"], ensure_ascii=False),
                            meta["summary_text"],
                            meta["message_count"],
                            now,
                            session_id,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO messages (session_id, role, content, metadata_json, created_at)
                        VALUES (?, 'user', ?, ?, ?)
                        """,
                        (session_id, user_query, json.dumps(user_meta, ensure_ascii=False), now),
                    )
                    conn.execute(
                        """
                        INSERT INTO messages (session_id, role, content, metadata_json, created_at)
                        VALUES (?, 'assistant', ?, ?, ?)
                        """,
                        (session_id, ai_answer, json.dumps(assistant_meta, ensure_ascii=False), now),
                    )

    def _build_memory_summary_unlocked(self, session_id: str) -> str:
        meta = self._meta.get(session_id) or {}
        topics = meta.get("memory_topics") or []
        msg_count = meta.get("message_count", 0)
        turns = msg_count // 2
        if turns == 0:
            return "No active conversation turns in memory."
        topic_str = ", ".join(topics[:8]) if topics else "General legal inquiry"
        return f"{turns} turn(s) in session memory • Focus: {topic_str}"

    def get_memory_state(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            if session_id not in self._sessions:
                self._load_session_from_db(session_id)
            meta = self._meta.get(session_id)
            if not meta:
                return {
                    "session_id": session_id,
                    "title": "New Legal Session",
                    "total_turns": 0,
                    "active_window_turns": 0,
                    "max_turns": self.max_turns,
                    "remembered_topics": [],
                    "summary": "No active conversation turns in memory.",
                }
            total_turns = meta.get("message_count", 0) // 2
            return {
                "session_id": session_id,
                "title": meta.get("title", "New Legal Session"),
                "total_turns": total_turns,
                "active_window_turns": min(total_turns, self.max_turns),
                "max_turns": self.max_turns,
                "remembered_topics": list(meta.get("memory_topics") or []),
                "summary": meta.get("summary_text") or self._build_memory_summary_unlocked(session_id),
            }

    def rename_session(self, session_id: str, title: str) -> bool:
        cleaned = _make_session_title(title, max_len=80)
        now = _utc_now()
        with self._lock:
            if session_id not in self._sessions and not self._load_session_from_db(session_id):
                return False
            self._meta[session_id]["title"] = cleaned
            self._meta[session_id]["updated_at"] = now
            if self.db_path is not None:
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                        (cleaned, now, session_id),
                    )
            return True

    def clear_session(self, session_id: str) -> bool:
        now = _utc_now()
        with self._lock:
            exists = session_id in self._sessions or self._load_session_from_db(session_id)
            if not exists:
                return False
            self._sessions[session_id].clear()
            self._msg_meta[session_id] = []
            if session_id in self._meta:
                self._meta[session_id]["message_count"] = 0
                self._meta[session_id]["memory_topics"] = []
                self._meta[session_id]["summary_text"] = ""
                self._meta[session_id]["updated_at"] = now
            if self.db_path is not None:
                with self._connect() as conn:
                    conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                    conn.execute(
                        """
                        UPDATE sessions
                        SET message_count = 0, memory_topics_json = '[]', summary_text = '', updated_at = ?
                        WHERE session_id = ?
                        """,
                        (now, session_id),
                    )
            return True

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            existed = session_id in self._sessions or self._load_session_from_db(session_id)
            self._sessions.pop(session_id, None)
            self._meta.pop(session_id, None)
            self._msg_meta.pop(session_id, None)
            if self.db_path is not None:
                with self._connect() as conn:
                    cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
                    existed = existed or cur.rowcount > 0
            return existed

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if self.db_path is not None:
                with self._connect() as conn:
                    rows = conn.execute(
                        """
                        SELECT s.session_id, s.title, s.memory_topics_json, s.summary_text,
                               s.message_count, s.created_at, s.updated_at,
                               (
                                   SELECT content FROM messages m
                                   WHERE m.session_id = s.session_id
                                   ORDER BY m.id DESC LIMIT 1
                               ) AS last_message
                        FROM sessions s
                        ORDER BY s.updated_at DESC
                        LIMIT ?
                        """,
                        (limit,),
                    ).fetchall()
                out: list[dict[str, Any]] = []
                for r in rows:
                    try:
                        topics = json.loads(r["memory_topics_json"] or "[]")
                    except json.JSONDecodeError:
                        topics = []
                    preview = " ".join((r["last_message"] or "").split())
                    if len(preview) > 90:
                        preview = preview[:89].rstrip() + "…"
                    out.append(
                        {
                            "session_id": r["session_id"],
                            "title": r["title"],
                            "message_count": r["message_count"],
                            "turns": r["message_count"] // 2,
                            "memory_topics": topics,
                            "summary": r["summary_text"] or "",
                            "preview": preview,
                            "created_at": r["created_at"],
                            "updated_at": r["updated_at"],
                        }
                    )
                return out

            # In-memory fallback listing
            sessions_list = sorted(
                self._meta.values(),
                key=lambda m: m.get("updated_at") or m.get("created_at") or "",
                reverse=True,
            )[:limit]
            out = []
            for m in sessions_list:
                sid = m["session_id"]
                msgs = self._sessions[sid].messages if sid in self._sessions else []
                preview = " ".join(str(msgs[-1].content).split()) if msgs else ""
                if len(preview) > 90:
                    preview = preview[:89].rstrip() + "…"
                out.append(
                    {
                        "session_id": sid,
                        "title": m.get("title", "New Legal Session"),
                        "message_count": m.get("message_count", 0),
                        "turns": m.get("message_count", 0) // 2,
                        "memory_topics": list(m.get("memory_topics") or []),
                        "summary": m.get("summary_text") or "",
                        "preview": preview,
                        "created_at": m.get("created_at"),
                        "updated_at": m.get("updated_at") or m.get("created_at"),
                    }
                )
            return out

    def get_messages_serialized(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            if session_id not in self._sessions:
                if not self._load_session_from_db(session_id):
                    return []
            msgs = self._sessions[session_id].messages
            meta_list = self._msg_meta.get(session_id, [])
            out: list[dict[str, Any]] = []
            for idx, m in enumerate(msgs):
                role = "user" if isinstance(m, HumanMessage) else "assistant"
                item: dict[str, Any] = {"role": role, "content": m.content}
                if idx < len(meta_list) and meta_list[idx]:
                    for key in (
                        "created_at",
                        "sources",
                        "detected_patterns",
                        "applied_filters",
                        "standalone_query",
                        "model_used",
                        "latency_ms",
                        "mode",
                    ):
                        if key in meta_list[idx]:
                            item[key] = meta_list[idx][key]
                out.append(item)
            return out
