"""One inference request on the exact frozen ML interpreter, using pipes only."""
import argparse
import base64
import io
import json
import sys

from prototype_core import MAX_BYTES, decode_image
from prototype_engine import ScreeningEngine


def encode_png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", required=True)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    # Original uploaded bytes are decoded in the locked evaluation runtime,
    # never in a temporary file or through UI-runtime preprocessing.
    image = decode_image(sys.stdin.buffer.read(MAX_BYTES + 1))
    engine = ScreeningEngine(args.store, args.threads)
    result = engine.analyse(image)
    result["preview"] = encode_png(result["preview"])
    result["overlays"] = {k: encode_png(v) for k, v in result["overlays"].items()}
    json.dump(result, sys.stdout, allow_nan=False, separators=(",", ":"))
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Do not echo paths, file data, uploaded names or raw exceptions.
        print(f"Inference worker failed: {type(exc).__name__}", file=sys.stderr)
        sys.exit(1)
