import threading
import unittest

from live_translate.core.scheduler import Scheduler
from live_translate.events import Phrase


def phrase(pid, final=True, revision=1, ended_at=0.0):
    return Phrase(pid, revision, final, ended_at - 1, ended_at)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.drops = []
        self.s = Scheduler(["gpu"], max_final_lag_s=10, max_draft_age_s=2, clock=self.clock,
                           on_drop=lambda stage, p, reason: self.drops.append((stage, p.phrase_id, reason)))

    def take(self, lane="gpu"):
        job = self.s.next(lane, timeout=0)
        if job is not None:
            self.s.done(job)
        return job and (job.stage, job.phrase.phrase_id)

    def test_finals_first_deepest_stage_first_then_drafts(self):
        self.s.offer_draft("gpu", "asr", 1, phrase(3, final=False), lambda: None)
        self.s.submit_final("gpu", "asr", 1, phrase(1), lambda: None)
        self.s.submit_final("gpu", "mt", 2, phrase(1), lambda: None)
        self.s.submit_final("gpu", "asr", 1, phrase(2), lambda: None)
        self.assertEqual([self.take() for _ in range(5)],
                         [("mt", 1), ("asr", 1), ("asr", 2), ("asr", 3), None])

    def test_draft_slot_keeps_only_newest(self):
        self.s.offer_draft("gpu", "asr", 1, phrase(1, False, 1), lambda: None)
        self.s.offer_draft("gpu", "asr", 1, phrase(1, False, 2), lambda: None)
        job = self.s.next("gpu", timeout=0)
        self.assertEqual(job.phrase.revision, 2)
        self.assertEqual(self.drops, [("asr", 1, "replaced")])

    def test_final_cancels_same_stage_drafts_and_rejects_late_ones(self):
        self.s.offer_draft("gpu", "asr", 1, phrase(1, False), lambda: None)
        self.s.offer_draft("gpu", "mt", 2, phrase(1, False), lambda: None)
        self.s.submit_final("gpu", "asr", 1, phrase(1), lambda: None)
        self.s.offer_draft("gpu", "asr", 1, phrase(1, False, 2), lambda: None)
        self.assertEqual(self.drops, [("asr", 1, "superseded_by_final"), ("asr", 1, "superseded_by_final")])
        # Stages number their work independently: the mt draft survives.
        self.assertEqual(self.take(), ("asr", 1))
        self.assertEqual(self.take(), ("mt", 1))
        self.assertIsNone(self.take())

    def test_expired_work_is_dropped_and_reported(self):
        self.s.submit_final("gpu", "asr", 1, phrase(1, ended_at=0), lambda: None)
        self.s.offer_draft("gpu", "asr", 1, phrase(2, False, ended_at=0), lambda: None)
        self.clock.now = 5
        self.assertEqual(self.take(), ("asr", 1))  # final still within its 10 s
        self.assertEqual(self.drops, [("asr", 2, "expired")])
        self.s.submit_final("gpu", "asr", 1, phrase(3, ended_at=0), lambda: None)  # submitted at 5
        self.clock.now = 16
        self.assertIsNone(self.take())
        self.assertIn(("asr", 3, "expired"), self.drops)

    def test_late_confirmed_final_is_not_dropped_on_arrival(self):
        self.clock.now = 30
        self.s.submit_final("gpu", "mt", 2, phrase(1, ended_at=0), lambda: None)  # audio 30 s old
        self.assertEqual(self.take(), ("mt", 1))
        self.assertEqual(self.drops, [])

    def test_idle_callback_waits_for_running_and_queued_finals(self):
        fired = []
        self.s.submit_final("gpu", "asr", 1, phrase(1), lambda: None)
        job = self.s.next("gpu", timeout=0)
        self.s.when_idle(lambda: fired.append(1))
        self.assertEqual(fired, [])
        self.s.submit_final("gpu", "mt", 2, phrase(1), lambda: None)  # follow-up while running
        self.s.done(job)
        self.assertEqual(fired, [])
        self.take()
        self.assertEqual(fired, [1])
        self.s.when_idle(lambda: fired.append(2))  # already idle: fires at once
        self.assertEqual(fired, [1, 2])

    def test_idle_fires_when_last_final_expires(self):
        fired = []
        self.s.submit_final("gpu", "asr", 1, phrase(1, ended_at=0), lambda: None)
        self.s.when_idle(lambda: fired.append(1))
        self.clock.now = 100
        self.assertIsNone(self.take())
        self.assertEqual(fired, [1])

    def test_clear_drops_everything_waiting(self):
        self.s.submit_final("gpu", "asr", 1, phrase(1), lambda: None)
        self.s.offer_draft("gpu", "asr", 1, phrase(2, False), lambda: None)
        self.s.clear("settings_changed")
        self.assertIsNone(self.take())
        self.assertEqual(len(self.drops), 2)

    def test_lanes_are_independent(self):
        s = Scheduler(["cuda", "cpu"], max_final_lag_s=10, max_draft_age_s=2, clock=self.clock)
        s.submit_final("cpu", "mt", 2, phrase(1), lambda: None)
        self.assertIsNone(s.next("cuda", timeout=0))
        self.assertEqual(s.next("cpu", timeout=0).stage, "mt")

    def test_worker_runs_jobs_and_close_wakes_it(self):
        ran = threading.Event()
        stop = threading.Event()
        thread = threading.Thread(target=self.s.run_worker, args=("gpu", stop))
        thread.start()
        self.s.submit_final("gpu", "asr", 1, phrase(1), ran.set)
        self.assertTrue(ran.wait(2))
        stop.set()
        self.s.close()
        thread.join(2)
        self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
