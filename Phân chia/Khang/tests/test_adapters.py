import unittest

from adas_baselines.adapters import BaseAdapter
from adas_baselines.contracts import FrameRecord, Timing


class DummyAdapter(BaseAdapter):
    name = "dummy"

    def _load(self):
        self.events.append("load")

    def _predict(self, frame, *, frame_id, timestamp_seconds):
        self.events.append("predict")
        return FrameRecord(frame_id, timestamp_seconds, timing=Timing(1, 2, 3))

    def _evaluate(self, records):
        self.events.append("evaluate")
        return {"frames": len(records)}

    def _close(self):
        self.events.append("close")

    def __init__(self):
        super().__init__()
        self.events = []


class AdapterTests(unittest.TestCase):
    def test_lifecycle_and_context_manager(self):
        adapter = DummyAdapter()
        with adapter as active:
            self.assertIs(active, adapter)
            record = active.predict(object(), frame_id="1", timestamp_seconds=0)
            self.assertEqual(active.evaluate([record]), {"frames": 1})
        self.assertEqual(adapter.events, ["load", "predict", "evaluate", "close"])

    def test_predict_before_load_and_after_close_is_rejected(self):
        adapter = DummyAdapter()
        with self.assertRaises(RuntimeError):
            adapter.predict(None, frame_id="1", timestamp_seconds=0)
        adapter.load()
        adapter.close()
        with self.assertRaises(RuntimeError):
            adapter.predict(None, frame_id="1", timestamp_seconds=0)

    def test_failed_load_cleans_up_and_permanently_closes_adapter(self):
        class FailingAdapter(DummyAdapter):
            def _load(self):
                self.events.append("load")
                raise ValueError("load failed")

        adapter = FailingAdapter()
        with self.assertRaisesRegex(ValueError, "load failed"):
            adapter.load()
        self.assertEqual(adapter.events, ["load", "close"])
        with self.assertRaises(RuntimeError):
            adapter.load()

    def test_cleanup_failure_is_chained_without_replacing_load_failure(self):
        class CleanupFailingAdapter(DummyAdapter):
            def _load(self):
                raise ValueError("load failed")

            def _close(self):
                raise RuntimeError("cleanup failed")

        adapter = CleanupFailingAdapter()
        with self.assertRaisesRegex(ValueError, "load failed") as raised:
            adapter.load()
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)
        self.assertEqual(str(raised.exception.__cause__), "cleanup failed")
        with self.assertRaisesRegex(RuntimeError, "adapter is closed"):
            adapter.load()


if __name__ == "__main__":
    unittest.main()
