"""Per-key pacing. A Gate sits in front of one (API key, limit group) and never lets a request go out
that would break the configured per-minute or per-day limits, so 429 errors stay rare."""
from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime
from zoneinfo import ZoneInfo


def day_string(tz: str, now: float | None = None) -> str:
    dt = datetime.fromtimestamp(now, ZoneInfo(tz)) if now is not None else datetime.now(ZoneInfo(tz))
    return dt.date().isoformat()


class Gate:
    def __init__(self, label: str, limits: dict, tz: str = "UTC", usage: tuple[int, int, bool] = (0, 0, False),
                 clock=time.time):
        self.label = label
        self.rpm = limits.get("rpm")
        self.tpm = limits.get("tpm")
        self.rpd = limits.get("rpd")
        self.tpd = limits.get("tpd")
        self.tz, self.clock = tz, clock
        self.day = day_string(tz, clock())
        self.calls, self.tokens, self.exhausted = usage
        self._next_ok = 0.0
        self._window: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    # ---- day handling
    def _roll_day(self) -> None:
        today = day_string(self.tz, self.clock())
        if today != self.day:
            self.day, self.calls, self.tokens, self.exhausted = today, 0, 0, False

    def exhausted_today(self, est_tokens: int = 0) -> bool:
        with self._lock:
            self._roll_day()
            if self.exhausted:
                return True
            if self.rpd is not None and self.calls >= self.rpd:
                return True
            if self.tpd is not None and self.tokens + est_tokens > self.tpd:
                return True
            return False

    def mark_exhausted(self) -> None:
        with self._lock:
            self._roll_day()
            self.exhausted = True

    # ---- minute pacing
    def _wait_locked(self, now: float, est_tokens: int) -> float:
        wait = max(0.0, self._next_ok - now)
        if self.tpm:
            while self._window and now - self._window[0][0] >= 60:
                self._window.popleft()
            used = sum(t for _, t in self._window)
            if used + est_tokens > self.tpm and self._window:
                need, freed, ready_at = used + est_tokens - self.tpm, 0, now
                for ts, tok in self._window:  # wait until enough old usage has aged out of the 60 s window
                    freed += tok
                    ready_at = ts + 60
                    if freed >= need:
                        break
                wait = max(wait, ready_at - now)
        return wait

    def wait_seconds(self, est_tokens: int) -> float:
        with self._lock:
            return self._wait_locked(self.clock(), est_tokens)

    def finish_request(self, tokens: int) -> None:
        with self._lock:
            self._roll_day()
            self.calls += 1
            self.tokens += tokens
            self._window.append((self.clock(), tokens))

    def cooldown(self, seconds: float) -> None:
        with self._lock:
            self._next_ok = max(self._next_ok, self.clock() + seconds)

    def wait_turn(self, est_tokens: int, stop: threading.Event, sleep=None) -> str:
        """Block until a request may go out. Check-and-start is atomic, so concurrent lanes cannot both slip
        through. Returns 'go', 'exhausted' (daily quota gone) or 'stop'."""
        while True:
            if stop.is_set():
                return "stop"
            with self._lock:
                self._roll_day()
                if self.exhausted or (self.rpd is not None and self.calls >= self.rpd) or \
                        (self.tpd is not None and self.tokens + est_tokens > self.tpd):
                    return "exhausted"
                now = self.clock()
                w = self._wait_locked(now, est_tokens)
                if w <= 0:
                    if self.rpm:
                        self._next_ok = max(self._next_ok, now) + 60.0 / self.rpm
                    # reserve the estimate now so parallel lanes see it; finish_request records the real number
                    self._window.append((now, est_tokens))
                    self.calls += 1
                    self.tokens += est_tokens
                    self._reserved = getattr(self, "_reserved", 0) + 1
                    return "go"
            if sleep:
                sleep(min(w, 1.0))
            elif stop.wait(min(w, 1.0)):
                return "stop"

    def settle(self, reserved_tokens: int, actual_tokens: int | None) -> None:
        """Replace the reservation with the real token count (or release it if the request failed)."""
        with self._lock:
            delta = (actual_tokens if actual_tokens is not None else 0) - reserved_tokens
            self.tokens += delta
            if actual_tokens is None:
                self.calls = max(0, self.calls - 1)
            for i, (ts, tok) in enumerate(self._window):
                if tok == reserved_tokens:
                    self._window[i] = (ts, actual_tokens if actual_tokens is not None else 0)
                    break
