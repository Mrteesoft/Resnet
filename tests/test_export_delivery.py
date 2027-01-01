"""Export allowlist, file integrity and privacy tests with synthetic files."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import export_delivery as d

class DeliveryTests(unittest.TestCase):
    def test_zip_integrity_and_allowlist(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            src, app, store, exp=(root/p for p in ("src","app","store","experiments"))
            for folder in (src,app,store,exp):
                folder.mkdir()
            def put(p, content):
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(content if isinstance(content,str) else json.dumps(content))
            for f in d.RUNTIME_FILES:
                put(src/f,"runtime:"+f)
                put(app/f,"runtime:"+f)
            for f in (*d.PIPELINE_FILES,"delivery_setup.py","delivery_run.py","deploy/DELIVERY_README.md"):
                if not (src/f).exists():
                    put(src/f,"source:"+f)
            for name in d.NAMES[:-1]:
                put(store/f"{name}.pt",name)
            metrics={name:{"n":2,"accuracy":.5} for name in d.NAMES}
            pairings={
                "model_config_sha256":("evaluation/model_config.json",{}),
                "test_report_sha256":("evaluation/test_report.json",{"test":metrics}),
                "external_report_sha256":("acrima_evaluation/external_report.json",{"external_test":metrics}),
                "gradcam_report_sha256":("gradcam_review/gradcam_report.json",{}),
                "gradcam_diagnostic_sha256":("gradcam_diagnostic/diagnostic_report.json",{}),
            }
            for _,(f,obj) in pairings.items():
                put(exp/f,obj)
            for f,obj in (("status.json",{"status":"complete"}),
                          ("evaluation/calibration.json",{"validation":metrics}),
                          ("gradcam_review/gradcam_summary.json",{}),
                          ("gradcam_diagnostic/diagnostic_summary.json",{})):
                put(exp/f,obj)
            put(store/"prototype_config.json",{
                "weights_sha256":{n:d.sha(store/f"{n}.pt") for n in d.NAMES[:-1]},
                "source_digests":{k:d.sha(exp/v[0]) for k,v in pairings.items()},
            })
            put(app/"private.jpg","DO NOT DISTRIBUTE")
            put(exp/"private_predictions.json","DO NOT DISTRIBUTE")
            out=root/"delivery.zip"
            with patch.multiple(d,SRC=src,APP=app,STORE=store,EXP=exp), \
                 patch.object(d,"verify_real_cases",return_value={"status":"passed"}), \
                 patch.object(d,"freeze",side_effect=[["torch==2.0+cpu","torchvision==0.15+cpu","numpy==1.2"],["streamlit==1.54.0"]]):
                d.build(out)
                with zipfile.ZipFile(out) as z:
                    self.assertIsNone(z.testzip())
                    self.assertFalse(any("private" in n for n in z.namelist()))
                    self.assertEqual(len([n for n in z.namelist() if n.endswith(".pt")]),3)
                    self.assertIn("glaucoma-research-prototype/SHA256SUMS",z.namelist())
                put(store/"resnet50.pt","changed")
                with self.assertRaises(RuntimeError):
                    d.build(root/"changed.zip")
                self.assertFalse((root/"changed.zip").exists())

if __name__ == "__main__":
    unittest.main()
