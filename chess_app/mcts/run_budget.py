"""Cooperative training deadlines and graceful scheduler stop requests."""
from contextlib import AbstractContextManager
from time import perf_counter
import signal


class RunBudget(AbstractContextManager):
    def __init__(self, seconds=None, *, clock=perf_counter):
        self.clock = clock
        self.started = clock()
        self.deadline = self.started + seconds if seconds is not None else None
        self.signal = None
        self.handlers = {}

    @property
    def training_done(self):
        return self.signal is not None or (self.deadline is not None and self.clock() >= self.deadline)

    @property
    def reason(self):
        return f'signal_{self.signal}' if self.signal is not None else 'training_time_budget' if self.training_done else 'round_budget'

    def remaining(self, limit):
        return max(0., min(limit, self.deadline - self.clock())) if self.deadline is not None else limit

    def __enter__(self):
        if self.deadline is not None:
            for name in ('SIGINT', 'SIGTERM', 'SIGUSR1'):
                number = getattr(signal, name, None)
                if number is not None:
                    self.handlers[number] = signal.getsignal(number)
                    signal.signal(number, self._request_stop)
        return self

    def _request_stop(self, number, _frame):
        self.signal = number

    def __exit__(self, *_):
        for number, handler in self.handlers.items():
            signal.signal(number, handler)
