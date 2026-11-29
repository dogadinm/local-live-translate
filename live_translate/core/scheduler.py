"""What each compute device does next.

A GPU runs one model call at a time anyway, so instead of a queue per stage
there is one ordered set of jobs per device ("lane") and one worker thread
for it. Order:

1. Finals, deepest stage first. Translating a phrase that is already
   recognised gets it on screen sooner than starting the next recognition.
2. Drafts, also deepest stage first. Each (lane, stage) has a single draft
   slot: a newer draft replaces the waiting one instead of queueing behind it.

So drafts only use time that finals leave free. A fast GPU shows them often;
a slow laptop shows fewer, without anyone tuning a rate. Work that waited
longer than its lag budget is dropped and reported, never silently kept.
"""
import itertools
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from ..events import Phrase

DropCallback = Callable[[str, Phrase, str], None]


@dataclass(slots=True)
class Job:
    lane: str
    stage: str
    depth: int          # position in the pipeline; deeper runs first
    phrase: Phrase
    run: Callable[[], None]
    submitted_at: float
    seq: int = 0
    priority: tuple = field(init=False)

    def __post_init__(self):
        self.priority = (self.depth, -self.seq)


class Scheduler:
    def __init__(self, lanes: Iterable[str], *, max_final_lag_s: float, max_draft_age_s: float,
                 clock: Callable[[], float] = time.monotonic,
                 on_drop: DropCallback | None = None,
                 on_start: Callable[[Job, float], None] | None = None):
        self._finals: dict[str, list[Job]] = {lane: [] for lane in lanes}
        self._drafts: dict[str, dict[str, Job]] = {lane: {} for lane in self._finals}
        self._max_final_lag = max_final_lag_s
        self._max_draft_age = max_draft_age_s
        self._clock = clock
        self._on_drop = on_drop or (lambda stage, phrase, reason: None)
        self._on_start = on_start or (lambda job, waited: None)
        self._cond = threading.Condition()
        self._seq = itertools.count()
        self._running = 0
        self._last_final: dict[str, int] = {}   # stage -> newest final phrase id
        self._idle_callbacks: list[Callable[[], None]] = []
        self._closed = False

    @property
    def lanes(self) -> list[str]:
        return list(self._finals)

    # --- producers ----------------------------------------------------------

    def submit_final(self, lane: str, stage: str, depth: int, phrase: Phrase,
                     run: Callable[[], None]) -> None:
        dropped = []
        with self._cond:
            if self._closed:
                return
            self._finals[lane].append(Job(lane, stage, depth, phrase, run, self._clock(), next(self._seq)))
            # A final supersedes waiting drafts of the same stage up to its id.
            # Stages may number their work differently, so only the same stage.
            if phrase.phrase_id > self._last_final.get(stage, 0):
                self._last_final[stage] = phrase.phrase_id
                for drafts in self._drafts.values():
                    job = drafts.get(stage)
                    if job is not None and job.phrase.phrase_id <= phrase.phrase_id:
                        del drafts[stage]
                        dropped.append((job, "superseded_by_final"))
            self._cond.notify_all()
        self._report(dropped)

    def offer_draft(self, lane: str, stage: str, depth: int, phrase: Phrase,
                    run: Callable[[], None]) -> None:
        dropped = []
        with self._cond:
            if self._closed:
                return
            job = Job(lane, stage, depth, phrase, run, self._clock(), next(self._seq))
            if phrase.phrase_id <= self._last_final.get(stage, 0):
                dropped.append((job, "superseded_by_final"))
            else:
                old = self._drafts[lane].get(stage)
                if old is not None:
                    dropped.append((old, "replaced"))
                self._drafts[lane][stage] = job
                self._cond.notify_all()
        self._report(dropped)

    def clear(self, reason: str = "cleared") -> None:
        """Drop all waiting work (e.g. languages changed). Running jobs finish."""
        dropped = []
        with self._cond:
            for lane in self._finals:
                dropped += [(job, reason) for job in self._finals[lane]]
                dropped += [(job, reason) for job in self._drafts[lane].values()]
                self._finals[lane].clear()
                self._drafts[lane].clear()
            idle = self._take_idle_callbacks()
        self._report(dropped)
        for callback in idle:
            callback()

    def when_idle(self, callback: Callable[[], None]) -> None:
        """Call once no final work is waiting or running (drafts do not count)."""
        with self._cond:
            self._idle_callbacks.append(callback)
            idle = self._take_idle_callbacks()
        for callback in idle:
            callback()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    # --- workers ------------------------------------------------------------

    def next(self, lane: str, timeout: float | None = None) -> Job | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            dropped = []
            idle = []
            job = None
            with self._cond:
                if self._closed:
                    return None
                self._prune(lane, dropped)
                if dropped:
                    idle = self._take_idle_callbacks()  # the last final may have expired
                finals = self._finals[lane]
                if finals:
                    job = max(finals, key=lambda j: j.priority)
                    finals.remove(job)
                elif self._drafts[lane]:
                    job = max(self._drafts[lane].values(), key=lambda j: j.priority)
                    del self._drafts[lane][job.stage]
                if job is not None:
                    self._running += 1
                elif not dropped:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        return None
                    self._cond.wait(remaining)
            self._report(dropped)
            for callback in idle:
                callback()
            if job is not None:
                self._on_start(job, self._clock() - job.submitted_at)
                return job

    def done(self, job: Job) -> None:
        with self._cond:
            self._running -= 1
            idle = self._take_idle_callbacks()
            self._cond.notify_all()
        for callback in idle:
            callback()

    def run_worker(self, lane: str, stop: threading.Event) -> None:
        """Worker loop; exceptions from jobs propagate to the caller."""
        while not stop.is_set():
            job = self.next(lane, timeout=0.1)
            if job is None:
                continue
            try:
                job.run()
            finally:
                self.done(job)

    # --- internals ----------------------------------------------------------

    def _prune(self, lane: str, dropped: list) -> None:
        now = self._clock()
        finals = self._finals[lane]
        # Finals: how long the job itself has waited. Measuring from the end
        # of its audio would drop text confirmed late (stream mode) on arrival.
        # Drafts: how old their audio is; a stale draft is worthless.
        expired = [job for job in finals if now - job.submitted_at > self._max_final_lag]
        for job in expired:
            finals.remove(job)
            dropped.append((job, "expired"))
        drafts = self._drafts[lane]
        for key, job in list(drafts.items()):
            if now - job.phrase.ended_at > self._max_draft_age:
                del drafts[key]
                dropped.append((job, "expired"))

    def _take_idle_callbacks(self) -> list[Callable[[], None]]:
        if self._running or any(self._finals.values()) or not self._idle_callbacks:
            return []
        callbacks, self._idle_callbacks = self._idle_callbacks, []
        return callbacks

    def _report(self, dropped) -> None:
        # Outside the lock: callbacks may log, count or touch the UI.
        for job, reason in dropped:
            self._on_drop(job.stage, job.phrase, reason)
