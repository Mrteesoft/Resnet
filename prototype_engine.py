"""Read-only inference and explanation service for the research prototype."""
import json
import math
import threading
from pathlib import Path

import numpy as np
import sklearn
import torch
import torchvision
from PIL import Image

from gradcam import gradcam, image_tensor, load_trained
from explain_metrics import fuse, flat, overlay
from preprocess_dataset import MEAN, STD
from prototype_core import MODELS, screening_decision

SCORE_TOLERANCE = 5e-5

def validate_config(cfg):
    if cfg.get("schema")!=1 or tuple(cfg.get("model_order",[]))!=MODELS:
        raise RuntimeError("Unexpected model configuration")
    if cfg.get("class_mapping")!={"normal":0,"glaucoma":1} or cfg.get("image_size")!=[224,224]:
        raise RuntimeError("Unexpected preprocessing/class mapping")
    if cfg.get("mean")!=list(MEAN) or cfg.get("std")!=list(STD):
        raise RuntimeError("Unexpected normalization")
    if cfg.get("ensemble")!="equal-weight arithmetic mean of glaucoma probabilities":
        raise RuntimeError("Unexpected ensemble rule")
    if cfg.get("threshold_rule")!="glaucoma if score >= threshold":
        raise RuntimeError("Unexpected screening rule")
    threshold = cfg.get("ensemble_threshold")
    if not isinstance(threshold,(float,int)) or not math.isfinite(threshold) or not 0<threshold<1:
        raise RuntimeError("Missing frozen threshold")
    if set(cfg.get("weights_sha256",{}))!=set(MODELS):
        raise RuntimeError("Missing weight digests")
    versions = {"torch":str(torch.__version__),"torchvision":str(torchvision.__version__),
                "numpy":np.__version__,"sklearn":sklearn.__version__,"pillow":Image.__version__}
    if cfg.get("versions")!=versions:
        raise RuntimeError("Runtime differs from locked training/evaluation software")
    return cfg

class ScreeningEngine:
    """Shared models, per-request local outputs, serialized hooks/inference."""
    def __init__(self, store, threads=4):
        store = Path(store)
        self.config = validate_config(json.loads((store/"prototype_config.json").read_text()))
        if not 1<=threads<=12:
            raise ValueError("Unexpected CPU thread limit")
        torch.set_num_threads(threads)
        self._lock = threading.Lock()
        self.models = {name:load_trained(name,store/f"{name}.pt",self.config["weights_sha256"][name]) for name in MODELS}

    def analyse(self, image):
        x = image_tensor(image)
        # Grad-CAM registers per-call hooks on shared model objects. Serialization
        # prevents an overlapping request from capturing another session's tensor.
        with self._lock:
            with torch.inference_mode():
                scores = {name:float(model(x).float().softmax(1)[0,1]) for name,model in self.models.items()}
            result = screening_decision(scores,self.config["ensemble_threshold"])
            maps = {}
            for name,model in self.models.items():
                cam, score = gradcam(model,name,x,result["target"])
                if abs(score-scores[name])>SCORE_TOLERANCE:
                    raise RuntimeError("Prediction changed during explanation")
                maps[name]=cam
            maps["ensemble"]=fuse([maps[name] for name in MODELS])
            # The original trained DenseNet case demonstrates that some maps
            # genuinely have no positive evidence. Never fabricate a heatmap.
            constant = {name:flat(cam) for name,cam in maps.items()}
            result["constant_maps"]=constant
            # Only token-free, metadata-free small pixel buffers are returned.
            result["preview"]=image.resize((224,224),Image.Resampling.BILINEAR)
            result["overlays"]={name:overlay(image,cam) for name,cam in maps.items() if not constant[name]}
            return result
