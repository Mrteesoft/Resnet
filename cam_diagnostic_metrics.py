"""Supplemental Grad-CAM raw dynamic-range diagnostics, not replacement maps."""
import numpy as np

NORMALIZATION_FLOOR = 1e-12

def classify_raw_cam(signed, resized_relu):
    """Replicate the original float32 range check and characterize blank maps.

    Return an exploratory scale-free map only when the float32 positive map
    has actual spatial variation. Amplifying near-zero values does not establish
    that the resulting map is meaningful or numerically reliable.
    """
    signed = np.asarray(signed, dtype=np.float32)
    raw = np.asarray(resized_relu, dtype=np.float32)
    if signed.ndim != 2 or raw.shape != (224,224):
        raise ValueError("Expected native 2D CAM and resized 224x224 CAM")
    if not np.isfinite(signed).all() or not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Invalid raw CAM values")
    low, high = float(raw.min()), float(raw.max())
    dynamic = float((raw-raw.min()).max())
    if dynamic > NORMALIZATION_FLOOR:
        reason = "original_nonconstant"
    elif dynamic > 0:
        reason = "below_original_normalization_floor"
    elif high == 0:
        reason = "no_positive_signal_after_relu"
    else:
        reason = "spatially_constant_positive"
    alternative = None
    if dynamic > 0:
        r64 = raw.astype(np.float64)
        alternative = ((r64-r64.min())/(r64.max()-r64.min())).astype(np.float32)
    return {
        "native_signed_min": float(signed.min()),
        "native_signed_max": float(signed.max()),
        "native_positive_fraction": float(np.mean(signed > 0)),
        "resized_positive_min": low,
        "resized_positive_max": high,
        "resized_dynamic_range_float32": dynamic,
        "resized_positive_fraction": float(np.mean(raw > 0)),
        "classification": reason,
    }, alternative
