"""Detect abrupt changes of fingertip force before normalization."""

import math


class ForceImpactDetector:
    def __init__(self, min_delta, min_rate, cooldown_s, max_gap_s):
        self.min_delta = min_delta
        self.min_rate = min_rate
        self.cooldown_s = cooldown_s
        self.max_gap_s = max_gap_s
        self._previous = None
        self._previous_time = None
        self._last_impact = -math.inf

    def update(self, vector, now):
        """Return (delta, rate) on an abrupt change; otherwise return None.

        Units are those of the SDK. This detects a force transient, not the
        identity of an obstacle. First samples, gaps and contact release are
        ignored, and a cooldown suppresses repeated cues from one transient.
        """
        vector = tuple(vector)
        if len(vector) != 3 or not all(math.isfinite(value) for value in (*vector, now)):
            self._previous = self._previous_time = None
            return None
        previous, previous_time = self._previous, self._previous_time
        self._previous, self._previous_time = vector, now
        if previous is None:
            return None
        dt = now - previous_time
        if dt <= 0.0 or dt > self.max_gap_s:
            return None
        if math.hypot(*vector) < self.min_delta:
            return None
        delta = math.dist(vector, previous)
        rate = delta / dt
        if (
            delta >= self.min_delta
            and rate >= self.min_rate
            and now - self._last_impact >= self.cooldown_s
        ):
            self._last_impact = now
            return delta, rate
        return None
