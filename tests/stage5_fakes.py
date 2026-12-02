"""离线测试用的最小 DB 假连接与假相似度服务。

按 SQL 片段匹配预置响应；不解析 SQL、不连 MySQL。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class FakeCursor:
    def __init__(self, responses: list[tuple[str, list[str], list[tuple]]]):
        self.responses = responses
        self.calls: list[tuple[str, tuple]] = []
        self.description: list[tuple[str]] | None = []
        self._rows: list[tuple] = []

    def execute(self, sql: str, params: tuple = ()) -> None:
        self.calls.append((sql, params))
        for needle, columns, rows in self.responses:
            if needle in sql:
                self.description = [(column,) for column in columns]
                self._rows = rows
                return
        self.description = []
        self._rows = []

    def fetchall(self) -> list[tuple]:
        return self._rows

    def fetchone(self) -> tuple | None:
        return self._rows[0] if self._rows else None

    def __enter__(self) -> "FakeCursor":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def close(self) -> None:
        return None


class FakeConnection:
    def __init__(self, responses: list[tuple[str, list[str], list[tuple]]]):
        self._cursor = FakeCursor(responses)
        self.closed = False

    def cursor(self) -> FakeCursor:
        return self._cursor

    def close(self) -> None:
        self.closed = True


@dataclass(frozen=True)
class FakeCandidate:
    doc_id: int
    episode_uri: str
    score: float


@dataclass(frozen=True)
class FakeSimilarityResult:
    episode_uri: str = "u1"
    doc_id: int = 0
    scheme: str = "A"
    candidates: tuple = ()
    zero_vector: bool = False


class FakeSimilarityService:
    def __init__(self, result=None, error: Exception | None = None, explanations=None):
        self.result = result
        self.error = error
        self.explanations = explanations or {}
        self.calls: list[tuple[str, str, int]] = []
        self.explain_calls: list[tuple[str, tuple]] = []

    def similar(self, episode_uri: str, scheme: str = "A", top_k: int = 10):
        self.calls.append((episode_uri, scheme, top_k))
        if self.error:
            raise self.error
        return self.result

    def explain_pair(self, seed_uri: str, candidate_uri: str, top_n: int = 4):
        self.explain_calls.append((seed_uri, candidate_uri))
        return self.explanations.get(candidate_uri, [])
