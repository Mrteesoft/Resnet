"""Audit an authorized ACRIMA ZIP without extracting untrusted paths."""
import hashlib
import io
import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from PIL import Image

EXPECTED = {"normal": 309, "glaucoma": 396}
# Original filename convention: Im001_ACRIMA.jpg (normal),
# Im686_g_ACRIMA.jpg (glaucoma). Fail closed on unexpected variants.
PATTERN = re.compile(r"Im(\d+)(_g)?_ACRIMA\.jpe?g", re.IGNORECASE)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MAX_IMAGE_BYTES = 32 * 1024 * 1024

def stage_acrima(archive, destination, rim_rows, expected=EXPECTED):
    """Copy only validated image bytes to a private temp directory."""
    destination = Path(destination)
    known_bytes = {r["sha256"] for r in rim_rows}
    known_pixels = {r["pixel_sha256"] for r in rim_rows}
    seen_ids, seen_bytes, seen_pixels = set(), set(), set()
    rows = []
    with zipfile.ZipFile(archive) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            if info.is_dir():
                continue
            p = PurePosixPath(info.filename)
            if "__MACOSX" in p.parts or p.name.startswith("._"):
                continue
            if p.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if not any("acrima" in part.lower() for part in p.parts):
                continue  # The source bundle may also contain other datasets.
            match = PATTERN.fullmatch(p.name)
            if not match:
                raise ValueError(f"Unrecognized ACRIMA image filename: {p.name}")
            ident = int(match.group(1))
            if ident in seen_ids:
                raise ValueError(f"Duplicate ACRIMA image ID: {ident}")
            if info.file_size < 1 or info.file_size > MAX_IMAGE_BYTES:
                raise ValueError(f"Unexpected ACRIMA image size: {p.name}")
            b = z.read(info)
            digest = hashlib.sha256(b).hexdigest()
            with Image.open(io.BytesIO(b)) as im:
                if im.format != "JPEG":
                    raise ValueError(f"Expected a JPEG image: {p.name}")
                im.verify()
            with Image.open(io.BytesIO(b)) as im:
                rgb = im.convert("RGB")
                pixel = hashlib.sha256(str(im.size).encode() + rgb.tobytes()).hexdigest()
            if digest in known_bytes or pixel in known_pixels:
                raise ValueError(f"Exact overlap with RIM-ONE DL: {p.name}")
            if digest in seen_bytes or pixel in seen_pixels:
                raise ValueError(f"Exact duplicate within ACRIMA: {p.name}")
            seen_ids.add(ident)
            seen_bytes.add(digest)
            seen_pixels.add(pixel)
            label = "glaucoma" if match.group(2) else "normal"
            # Use only the strictly matched basename, never ZIP member paths.
            target = destination / p.name
            with target.open("xb") as f:
                f.write(b)
            rows.append({"destination": p.name, "label": label, "sha256": digest,
                         "pixel_sha256": pixel})
    counts = Counter(r["label"] for r in rows)
    if counts != expected:
        raise ValueError(f"ACRIMA counts mismatch: {dict(counts)}; expected {expected}. "
                         "Supply the original ZIP containing the JPEGs, not a nested archive.")
    return sorted(rows, key=lambda r: r["destination"])
