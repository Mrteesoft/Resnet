"""Pipe protocol tests with synthetic pixels; no trained weights required."""
import base64
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from prototype_client import WorkerClient, decode_reply
from prototype_core import MODELS, screening_decision


def sample():
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), "navy").save(buf, format="PNG")
    return buf.getvalue()


def reply():
    png = base64.b64encode(sample()).decode("ascii")
    result = screening_decision(dict(zip(MODELS, (.1, .8, .9))), .6649337808291117)
    result["constant_maps"] = {k: k == "densenet121" for k in (*MODELS, "ensemble")}
    result["preview"] = png
    result["overlays"] = {k: png for k, v in result["constant_maps"].items() if not v}
    return result


class WorkerProtocolTests(unittest.TestCase):
    def test_decoding(self):
        out = decode_reply(json.dumps(reply()).encode())
        self.assertEqual(out["preview"].size, (224, 224))
        self.assertEqual(out["target"], 0)
        self.assertEqual(set(out["overlays"]), {"resnet50", "efficientnet_b0", "ensemble"})

    def test_bad_decision(self):
        content = reply()
        content["target"] = 1
        with self.assertRaises(ValueError):
            decode_reply(json.dumps(content).encode())

    def test_malformed_overlay(self):
        content = reply()
        content["overlays"]["ensemble"] = "invalid!"
        with self.assertRaises(ValueError):
            decode_reply(json.dumps(content).encode())

    def test_constant_map_not_represented(self):
        content = reply()
        content["overlays"]["densenet121"] = content["preview"]
        with self.assertRaises(ValueError):
            decode_reply(json.dumps(content).encode())

    def test_subprocess_pipes(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = Path(directory) / "worker.py"
            expected = sample()
            raw = json.dumps(reply()).encode()
            worker.write_text(
                "import sys\n"
                f"assert sys.stdin.buffer.read() == {expected!r}\n"
                f"sys.stdout.buffer.write({raw!r})\n"
            )
            result = WorkerClient(sys.executable, directory, 1, worker).analyse(expected)
            self.assertEqual(result["preview"].size, (224, 224))
            self.assertEqual(list(Path(directory).iterdir()), [worker])


if __name__ == "__main__":
    unittest.main()
