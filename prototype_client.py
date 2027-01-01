"""UI-to-worker adapter. No ML imports, network endpoints or image files."""
import base64
import json
import subprocess
import threading
from pathlib import Path

from prototype_core import MAX_BYTES, MODELS, decode_image, screening_decision

MAX_REPLY = 4 * 1024 * 1024
MAX_IMAGE_REPLY = 512 * 1024
NAMES = {*MODELS, "ensemble"}


def decode_reply_image(encoded):
    if not isinstance(encoded, str) or len(encoded) > MAX_IMAGE_REPLY:
        raise ValueError("Invalid worker image")
    im = decode_image(base64.b64decode(encoded, validate=True))
    if im.size != (224, 224):
        raise ValueError("Unexpected worker image dimensions")
    return im


def decode_reply(raw):
    if not 0 < len(raw) <= MAX_REPLY:
        raise ValueError("Unexpected response size")
    reply = json.loads(raw)
    expected = screening_decision(reply["scores"], reply["threshold"])
    if any(reply[k] != v for k, v in expected.items()):
        raise ValueError("Worker decision mismatch")
    flags = reply["constant_maps"]
    if set(flags) != NAMES or any(type(v) is not bool for v in flags.values()):
        raise ValueError("Invalid Grad-CAM flags")
    overlays = reply["overlays"]
    if set(overlays) != {k for k, v in flags.items() if not v}:
        raise ValueError("Invalid Grad-CAM overlays")
    return {
        **expected, "constant_maps": flags,
        "preview": decode_reply_image(reply["preview"]),
        "overlays": {k: decode_reply_image(v) for k, v in overlays.items()},
    }


class WorkerClient:
    """Serialize per-request subprocesses to bound VPS resource use."""
    def __init__(self, python, store, threads, worker=None):
        # Do not resolve the interpreter symlink: invoking a venv's python by
        # its own pathname is necessary for its pyvenv.cfg / dependencies.
        self.python = str(Path(python).absolute())
        if not Path(self.python).is_file():
            raise FileNotFoundError("Frozen ML interpreter not found")
        self.store = str(Path(store).absolute())
        self.worker = str(Path(worker or Path(__file__).with_name("prototype_worker.py")).absolute())
        if not 1 <= threads <= 4:
            raise ValueError("Invalid worker CPU limit")
        self.threads = threads
        self.lock = threading.Lock()

    def analyse(self, data):
        if not isinstance(data, bytes) or not 0 < len(data) <= MAX_BYTES:
            raise ValueError("Invalid upload size")
        # Lock is shared across Streamlit sessions by cache_resource, but
        # inputs and outputs are local to the request, not cached.
        if not self.lock.acquire(timeout=180):
            raise RuntimeError("Inference worker is busy")
        try:
            completed = subprocess.run(
                [self.python, "-E", "-s", "-B", self.worker, "--store",
                 self.store, "--threads", str(self.threads)],
                input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                cwd=str(Path(self.worker).parent), timeout=180, check=True,
            )
            return decode_reply(completed.stdout)
        finally:
            self.lock.release()
