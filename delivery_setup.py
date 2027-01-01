"""Install the two independent environments for the delivered ZIP."""
import platform
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent

def run(*args):
    subprocess.run([str(a) for a in args], cwd=BASE, check=True)

def main():
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Python 3.12 (the original VPS interpreter minor version).")
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise SystemExit("Use x86-64 Linux or Ubuntu WSL2 on Windows.")
    for name in (".ml-venv", ".ui-venv"):
        run(sys.executable, "-m", "venv", BASE / name)
    ml = BASE / ".ml-venv/bin/python"
    ui = BASE / ".ui-venv/bin/python"
    # The exact CPU wheels come from the official PyTorch CPU wheel index.
    # Install the independently captured dependencies from PyPI.
    run(ml, "-m", "pip", "install", "--no-deps", "--index-url",
        "https://download.pytorch.org/whl/cpu", "-r", "requirements-torch.txt")
    run(ml, "-m", "pip", "install", "-r", "requirements-ml.txt")
    run(ui, "-m", "pip", "install", "-r", "requirements-ui.txt")
    for interpreter in (ml, ui):
        run(interpreter, "-m", "pip", "check")
    run(ml, "prototype_smoke.py", "--store", BASE / "model_store", "--threads", "2")
    run(ui, "-m", "unittest", "discover", "-s", "tests", "-p", "test_prototype_*.py", "-v")
    run(ui, "-c", """
import io
from PIL import Image
from prototype_client import WorkerClient
from pathlib import Path
base = Path.cwd()
buf = io.BytesIO()
Image.new("RGB", (224, 224), "navy").save(buf, format="PNG")
out = WorkerClient(base / ".ml-venv/bin/python", base / "model_store", 2).analyse(buf.getvalue())
assert out["preview"].size == (224, 224)
print("Local UI-to-inference integration passed.")
""")
    run(ui, "-c", """
from streamlit.testing.v1 import AppTest
app = AppTest.from_file("prototype_app.py", default_timeout=40).run()
assert not app.exception
assert app.title[0].value == "Glaucoma screening"
assert app.button[0].disabled
print("Initial UI test passed.")
""")
    print("Setup complete. Run: python3.12 delivery_run.py")

if __name__ == "__main__":
    main()
