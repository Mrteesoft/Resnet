"""Launch the delivered research prototype on your own computer."""
import os
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent

def main():
    ml, ui = BASE / ".ml-venv/bin/python", BASE / ".ui-venv/bin/python"
    if not ml.is_file() or not ui.is_file():
        raise SystemExit("Run python3.12 delivery_setup.py first.")
    threads = str(min(4, max(1, (os.cpu_count() or 2)//2)))
    env = os.environ.copy()
    env.update(RESNET_PROTOTYPE_STORE=str(BASE / "model_store"),
               RESNET_PROTOTYPE_PYTHON=str(ml), RESNET_PROTOTYPE_THREADS=threads,
               OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
               STREAMLIT_BROWSER_GATHER_USAGE_STATS="false", PYTHONDONTWRITEBYTECODE="1")
    print("Open http://127.0.0.1:8501 in your browser. Press Ctrl+C to stop.")
    subprocess.run([str(ui), "-m", "streamlit", "run", str(BASE / "prototype_app.py"),
                    "--server.address", "127.0.0.1", "--server.port", "8501",
                    "--server.headless", "true"], env=env, cwd=BASE, check=True)

if __name__ == "__main__":
    main()
