"""Session-scoped conversation memory."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ConversationTurn:
    role: str
    content: str
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {"role": self.role, "content": self.content, "created_at": self.created_at}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationTurn":
        return cls(
            role=str(data.get("role") or ""),
            content=str(data.get("content") or ""),
            created_at=float(data.get("created_at") or time.time()),
        )


class ConversationStore:
    """Simple in-memory store keyed by browser session id."""

    backend_name = "memory"

    def __init__(self, max_turns: int):
        self.max_turns = max_turns
        self._sessions: Dict[str, List[ConversationTurn]] = {}

    def ensure_session(self, session_id: Optional[str] = None) -> str:
        sid = (session_id or "").strip() or str(uuid.uuid4())
        self._sessions.setdefault(sid, [])
        return sid

    def history(self, session_id: str) -> List[Dict[str, str]]:
        turns = self._sessions.get(session_id, [])
        return [{"role": turn.role, "content": turn.content} for turn in turns[-self.max_turns :]]

    def add_turn(self, session_id: str, user_text: str, assistant_text: str) -> None:
        turns = self._sessions.setdefault(session_id, [])
        turns.append(ConversationTurn(role="user", content=user_text))
        turns.append(ConversationTurn(role="assistant", content=assistant_text))
        if len(turns) > self.max_turns * 2:
            del turns[: len(turns) - (self.max_turns * 2)]

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


class RedisConversationStore(ConversationStore):
    """Redis-backed store using the same browser session ids."""

    backend_name = "redis"

    def __init__(
        self,
        max_turns: int,
        redis_url: str,
        key_prefix: str = "voice_assistant:session",
        ttl_seconds: int = 0,
    ):
        self.max_turns = max_turns
        self.redis_url = redis_url
        self.key_prefix = key_prefix.rstrip(":")
        self.ttl_seconds = ttl_seconds
        self._client = self._redis_client(redis_url)

    def ensure_session(self, session_id: Optional[str] = None) -> str:
        return (session_id or "").strip() or str(uuid.uuid4())

    def history(self, session_id: str) -> List[Dict[str, str]]:
        raw_turns = self._client.lrange(self._key(session_id), -self.max_turns, -1)
        turns = []
        for raw_turn in raw_turns:
            try:
                turn = ConversationTurn.from_dict(json.loads(raw_turn))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if turn.role and turn.content:
                turns.append({"role": turn.role, "content": turn.content})
        return turns

    def add_turn(self, session_id: str, user_text: str, assistant_text: str) -> None:
        key = self._key(session_id)
        payloads = [
            json.dumps(ConversationTurn(role="user", content=user_text).to_dict(), ensure_ascii=False),
            json.dumps(ConversationTurn(role="assistant", content=assistant_text).to_dict(), ensure_ascii=False),
        ]
        pipeline = self._client.pipeline()
        pipeline.rpush(key, *payloads)
        pipeline.ltrim(key, -(self.max_turns * 2), -1)
        if self.ttl_seconds > 0:
            pipeline.expire(key, self.ttl_seconds)
        pipeline.execute()

    def reset(self, session_id: str) -> None:
        self._client.delete(self._key(session_id))

    def _key(self, session_id: str) -> str:
        return f"{self.key_prefix}:{session_id}"

    @staticmethod
    def _redis_client(redis_url: str):
        try:
            import redis
        except ImportError as exc:
            raise RuntimeError("Redis memory requires the 'redis' Python package. Run pip install -r requirements.txt.") from exc
        client = redis.Redis.from_url(redis_url, decode_responses=True)
        client.ping()
        return client


def create_conversation_store(
    max_turns: int,
    backend: str = "memory",
    redis_url: str = "",
    redis_key_prefix: str = "voice_assistant:session",
    redis_ttl_seconds: int = 0,
) -> ConversationStore:
    selected = (backend or "memory").strip().lower()
    if selected == "redis":
        if not redis_url:
            raise RuntimeError("Redis memory backend requires REDIS_URL.")
        return RedisConversationStore(max_turns, redis_url, redis_key_prefix, redis_ttl_seconds)
    return ConversationStore(max_turns)
