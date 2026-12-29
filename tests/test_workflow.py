import json
import tempfile
import unittest
from pathlib import Path
from workflow import Budget, latest_checkpoint, save_checkpoint, write_json

class WorkflowTests(unittest.TestCase):
    def test_budget(self):
        now = [0]
        b = Budget(2, 1, lambda: now[0])
        self.assertTrue(b.can_start())
        now[0] = 25
        b.finished_epoch(25)
        self.assertTrue(b.can_start())
        now[0] = 50
        b.finished_epoch(25)
        self.assertFalse(b.can_start())

    def test_time_reserve(self):
        now = [0]
        b = Budget(10, 1, lambda: now[0])
        now[0] = 31
        b.finished_epoch(31)
        self.assertFalse(b.can_start())

    def test_restart_latest_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump = lambda state, f: f.write(json.dumps(state).encode())
            load = lambda p: json.loads(p.read_text())
            validate = lambda s: self.assertEqual(s["model"], "resnet50")
            for epoch in range(1, 4):
                save_checkpoint(root, {"epoch": epoch, "model": "resnet50"}, dump)
            self.assertEqual(len(list(root.glob("*.pt"))), 2)
            self.assertEqual(latest_checkpoint(root, load, validate)["epoch"], 3)
            (root / "epoch-0003.pt").write_text("corrupt")
            self.assertEqual(latest_checkpoint(root, load, validate)["epoch"], 2)
            (root / "epoch-0002.pt").write_text("corrupt")
            with self.assertRaises(RuntimeError):
                latest_checkpoint(root, load, validate)

    def test_interrupted_write_preserves_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump = lambda state, f: f.write(json.dumps(state).encode())
            save_checkpoint(root, {"epoch": 1}, dump)
            def fail(state, f):
                f.write(b"partial")
                raise OSError("interrupted")
            with self.assertRaises(OSError):
                save_checkpoint(root, {"epoch": 2}, fail)
            self.assertEqual(latest_checkpoint(root, lambda p: json.loads(p.read_text()), lambda s: None)["epoch"], 1)
            write_json(root / "status.json", {"epoch": 1})
            self.assertEqual(json.loads((root / "status.json").read_text())["epoch"], 1)

if __name__ == "__main__":
    unittest.main()
