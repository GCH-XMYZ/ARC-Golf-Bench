"""First confirmed terminal cause wins; records are independent of scoring."""
import threading
import time

NORMAL_ENDS = frozenset({'agent_finished', 'task_timeout', 'output_cap'})


class Termination:
    def __init__(self):
        self._lock = threading.Lock()
        self.event = threading.Event()
        self._value = None

    def set(self, reason, **details):
        with self._lock:
            if self._value is None:
                self._value = {'reason': reason, 'observed_at': time.time(),
                               'monotonic': time.monotonic(), **details}
                self.event.set()
            return dict(self._value)

    def get(self):
        with self._lock:
            return dict(self._value) if self._value else None


def completion(reason):
    return 'completed' if reason in NORMAL_ENDS else 'incomplete'
