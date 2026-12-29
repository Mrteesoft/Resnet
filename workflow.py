"""Session control and durable checkpoint I/O (independent of PyTorch)."""
import hashlib
import json
import os
import re
import time
from pathlib import Path

MODELS = ("resnet50", "densenet121", "efficientnet_b0")
ZIP_SHA = "85aed5f95c794f52d11b6ed953032108a66576ffcff4b587365df467491b603d"
MANIFEST_SHA = "511755d6be60775d5d0ff7720330c7c2902622dcaade11cca0a67fed2b9ef758"

def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def write_json(path, obj):
    atomic_write(path, lambda f: f.write((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()))

def candidates(directory):
    directory = Path(directory)
    files = [p for p in directory.glob("epoch-*.pt")
             if re.fullmatch(r"epoch-\d{4}\.pt", p.name)]
    return sorted(files, reverse=True)

def latest_checkpoint(directory, load, validate):
    files = candidates(directory)
    errors = []
    for path in files:
        try:
            state = load(path)
            validate(state)
            if state["epoch"] != int(path.stem.split("-")[1]):
                raise ValueError("Epoch/file mismatch")
            return state
        except Exception as e:
            errors.append(f"{path.name}: {e}")
            print(f"Checkpoint rejected: {errors[-1]}", flush=True)
    if files:
        raise RuntimeError("No valid checkpoint; refusing to restart: " + "; ".join(errors))
    return None

def save_checkpoint(directory, state, dump):
    directory = Path(directory)
    epoch = state["epoch"]
    path = directory / f"epoch-{epoch:04d}.pt"
    atomic_write(path, lambda f: dump(state, f))
    # Retain the newest two complete checkpoints for recovery.
    for old in candidates(directory)[2:]:
        old.unlink()
    return path

class Budget:
    def __init__(self, epochs, minutes, clock=time.monotonic):
        if epochs < 1 or minutes <= 0:
            raise ValueError("Session limits must be positive")
        self.epochs, self.minutes, self.clock = epochs, minutes, clock
        self.start, self.used, self.last_duration = clock(), 0, 0

    def can_start(self):
        return self.used < self.epochs and self.clock() - self.start + self.last_duration < self.minutes * 60

    def finished_epoch(self, duration):
        self.used += 1
        self.last_duration = duration
