"""Recreate the exact verified hospital-based split from the official local ZIP."""
import argparse
from pathlib import Path
from prepare_dataset import prepare
from workflow import ZIP_SHA, MANIFEST_SHA, sha256

def setup(archive, output):
    archive, output = Path(archive), Path(output)
    if sha256(archive) != ZIP_SHA:
        raise ValueError("ZIP checksum mismatch. Use the original RIM-ONE DL archive.")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} is not empty. Use a new empty folder to avoid stale images.")
    prepare(archive, output)
    if sha256(output / "manifest.csv") != MANIFEST_SHA:
        raise RuntimeError("Split checksum mismatch. Do not train; verify dataset/dependencies.")
    print("Verified original dataset and exact 249/62/174 split.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive")
    p.add_argument("output")
    a = p.parse_args()
    setup(a.archive, a.output)
