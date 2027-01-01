"""Pure in-memory upload validation and frozen screening decision logic."""
import hashlib
import io
import math
import warnings
from PIL import Image, UnidentifiedImageError

MODELS = ("resnet50","densenet121","efficientnet_b0")
MODEL_LABELS = {"resnet50":"ResNet50","densenet121":"DenseNet121","efficientnet_b0":"EfficientNet-B0"}
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
MIN_SIDE = 128
SUPPORTED = {"JPEG","PNG"}
DISCLAIMER = ("Research prototype only. Not a medical device, diagnosis, or clinical screening service. "
              "Use only authorized research images. A low-concern result does not rule out glaucoma.")

class ImageValidationError(ValueError):
    pass

def decode_image(data):
    """Validate actual file bytes; decode pixels in memory, strip metadata."""
    if not isinstance(data,(bytes,bytearray)) or not 0 < len(data) <= MAX_BYTES:
        raise ImageValidationError("Choose a nonempty JPG or PNG image up to 10 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error",Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                if im.format not in SUPPORTED:
                    raise ImageValidationError("Only genuine JPEG and PNG images are accepted.")
                w,h = im.size
                if min(w,h) < MIN_SIDE or w*h > MAX_PIXELS:
                    raise ImageValidationError("Use an image at least 128 × 128 pixels and no larger than 20 megapixels.")
                if getattr(im,"n_frames",1) != 1:
                    raise ImageValidationError("Animated or multi-frame images are not supported.")
                im.verify()
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                # The original evaluation converts decoded pixels to RGB without
                # EXIF orientation transforms. Preserve that pipeline exactly.
                rgb = im.convert("RGB")
                clean = Image.frombytes("RGB",rgb.size,rgb.tobytes())
                return clean
    except ImageValidationError:
        raise
    except (UnidentifiedImageError,OSError,ValueError,SyntaxError,Image.DecompressionBombError,Image.DecompressionBombWarning) as exc:
        raise ImageValidationError("The file is not a readable JPEG or PNG image.") from exc

def file_digest(data):
    return hashlib.sha256(data).hexdigest()

def screening_decision(scores, threshold):
    """Apply the existing equal-weight ensemble with the frozen cutoff."""
    if set(scores)!=set(MODELS) or not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Invalid model scores or threshold")
    scores = {name:float(scores[name]) for name in MODELS}
    if any(not math.isfinite(p) or not 0<=p<=1 for p in scores.values()):
        raise ValueError("Scores must be finite and between zero and one")
    ensemble = sum(scores.values())/3.0
    target = int(ensemble >= threshold)
    return {"scores":scores,"ensemble_score":ensemble,"target":target,
            "label":"Refer for review" if target else "Low concern",
            # This is an uncalibrated score for the selected class, not clinical
            # confidence; it may be <50% because the cutoff is not 0.5.
            "selected_class_score":ensemble if target else 1-ensemble,
            "threshold":threshold}
