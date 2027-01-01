"""Run with private model store as the service user before starting Streamlit."""
import argparse
from PIL import Image
from prototype_core import MODELS
from prototype_engine import ScreeningEngine

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--store",required=True)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    engine=ScreeningEngine(a.store,a.threads)
    # Deliberately synthetic input to test software plumbing, not diagnosis.
    im=Image.new("RGB",(224,224),(80,40,20))
    r=engine.analyse(im)
    expected=sum(r["scores"].values())/3
    assert abs(r["ensemble_score"]-expected)<1e-12
    assert r["target"]==int(expected>=r["threshold"])
    assert set(r["constant_maps"])=={*MODELS,"ensemble"}
    assert r["preview"].size==(224,224)
    assert set(r["overlays"])=={k for k,v in r["constant_maps"].items() if not v}
    assert all(v.size==(224,224) for v in r["overlays"].values())
    assert all(p.grad is None for model in engine.models.values() for p in model.parameters())
    assert all(not m._forward_hooks for model in engine.models.values() for m in model.modules())
    print("Private trained-model integration smoke test passed (synthetic input only).",flush=True)
    print(f"Frozen threshold verified: {engine.config['ensemble_threshold']:.12f}",flush=True)

if __name__=="__main__":
    main()
