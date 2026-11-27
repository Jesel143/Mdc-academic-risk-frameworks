from pathlib import Path
import os
import subprocess
import sys

PROJECT_DIR = Path(__file__).resolve().parent
APP_FILE = PROJECT_DIR / "app.py"

if not APP_FILE.exists():
    raise FileNotFoundError(f"Cannot find {APP_FILE}")

# Use the same Python interpreter selected in PyCharm.
env = os.environ.copy()
env.setdefault("OPENBLAS_NUM_THREADS", "1")
env.setdefault("OMP_NUM_THREADS", "1")
env.setdefault("MKL_NUM_THREADS", "1")
env.setdefault("NUMEXPR_NUM_THREADS", "1")

command = [
    sys.executable,
    "-m",
    "streamlit",
    "run",
    str(APP_FILE),
    "--server.fileWatcherType",
    "none",
]

print("Starting the Student Academic Risk Dashboard...")
print("Open the browser address shown by Streamlit, normally http://localhost:8501")
subprocess.run(command, cwd=PROJECT_DIR, env=env, check=True)
