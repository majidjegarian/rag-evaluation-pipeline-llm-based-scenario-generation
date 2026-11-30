"""Launch one of the dashboards, e.g. `python run.py metrics`."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APPS = {
    "retrieval": ("web_retriever/app.py", 8504),
    "metrics": ("web_metrics/app.py", 8505),
    "answers": ("web_llm/app.py", 8506),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", choices=APPS)
    parser.add_argument("--port", type=int, help="Override the default port")
    args = parser.parse_args()

    relative_path, default_port = APPS[args.app]
    port = args.port or default_port
    if not 1 <= port <= 65535:
        parser.error("--port must be between 1 and 65535")

    command = [
        sys.executable, "-m", "streamlit", "run", str(ROOT / relative_path),
        "--server.address", "localhost", "--server.port", str(port),
    ]
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
