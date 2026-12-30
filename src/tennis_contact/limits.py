"""Daily limits for the public page, so that nobody can use up the server or the LLM credit.

Counts live in memory only: they are gone after a restart, and no address is stored on disk. A
visitor can get around the limit per visitor (another network); the limit for everybody together is
the one that bounds the cost.
"""

from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime
from threading import Lock


def _today() -> date:
    return datetime.now(UTC).date()


class DailyLimit:
    def __init__(self, per_visitor: int, total: int, today: Callable[[], date] = _today):
        self.per_visitor, self.total, self.today = per_visitor, total, today
        self._day, self._counts, self._lock = today(), Counter(), Lock()

    def allow(self, visitor: str) -> bool:
        """Count one use by ``visitor``; False, and nothing counted, when a limit is reached."""
        with self._lock:
            if self.today() != self._day:
                self._day, self._counts = self.today(), Counter()
            if self._counts.total() >= self.total or self._counts[visitor] >= self.per_visitor:
                return False
            self._counts[visitor] += 1
            return True
